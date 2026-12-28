"""Offline regression tests with synthetic counters and a fake monitor."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from bridge import server,replay
from report import audit,rates,read_trace,unwrap_total,total_factor

class TestMonitor(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def fixture(self):
        path=self.root
        def events(file,items):
            file.write_text(''.join(json.dumps(item)+'\n' for item in items))
        events(path/'replays.jsonl',[dict(action='START',cycle=1,label='sample',request_ns=1,ack_ns=2),
                                     dict(action='STOP',cycle=1,label='sample',request_ns=2000000,ack_ns=2000001)])
        for host in ['head','worker']:
            root=path/host
            devices={}
            for i in range(4):
                name=f'pf{i}'
                devices[name]=dict(bdf=name,links=[dict(gpu=i*2+j,dpn=j,endpoint=str(j)) for j in range(2)])
                (root/name).mkdir(parents=True)
                with (root/name/'0001.csv').open('w') as f:
                    out=csv.writer(f)
                    out.writerow(['sample_id','start_rtc_ns','skew_ns']+
                                 [f'link{k}_pcie_link_{x}_bytes' for k in (0,1)
                                  for x in ('inbound','outbound','inbound_data','outbound_data')]+
                                 ['port0_rx_bytes','port0_tx_bytes','port1_rx_bytes','port1_tx_bytes'])
                    for n in range(3):
                        out.writerow([n,n*1000000,1]+[n,n,n*2000000,10]*2+
                                     [n*3000000,n*1000000,n*3000000,n*1000000])
            (root/'topology.json').write_text(json.dumps(dict(host=host,devices=devices)))
            events(root/'events.jsonl',[dict(event='READY',results={pf:[1,1000000,0] for pf in devices}),
                                        dict(event='DONE',results={pf:[1,3,0,1,3000000] for pf in devices})])
        return path/'head/pf0/0001.csv'

    def test_default_profile(self):
        self.fixture()
        for file in self.root.glob('*/*/*.csv'):
            with file.open() as source:
                data=list(csv.reader(source))
            with file.open('w') as out:
                csv.writer(out).writerows([[v for i,v in enumerate(r) if i not in (5,6,9,10)] for r in data])
        for j in ('head','worker'):
            path=self.root/j/'topology.json'
            t=json.loads(path.read_text())
            t['host']='R6KD-CX8aaS-GPU-05' if j=='head' else 'R6KD-CX8aaS-GPU-06'
            t['devices']['pf0'].update(firmware='40.46.5020',bdf='0000:03:00.0')
            path.write_text(json.dumps(t))
        q,links,ports=audit(self.root)
        self.assertEqual(links[0]['in_total_GB_s'],.000004)
        self.assertEqual(links[1]['out_total_GB_s'],.000004)
        self.assertEqual(links[2]['bytes_per_count'],None)
        self.assertTrue(all('payload' not in k for r in links for k in r))
        self.assertNotIn('payload',(self.root/'gpu-links.csv').read_text())
        self.assertEqual(ports[0]['rx_GB_s'],3)
        self.assertEqual(ports[1]['tx_GB_s'],1)

    def test_reject_legacy_columns_when_four_types_declared(self):
        from agent import COUNTER_TYPES
        self.fixture()
        file=self.root/'head/topology.json'
        topo=json.loads(file.read_text())
        topo['counter_types']=COUNTER_TYPES
        file.write_text(json.dumps(topo))
        with self.assertRaisesRegex(ValueError,'counter types'):
            audit(self.root)

    def test_unverified_firmware(self):
        self.assertIsNone(total_factor('R6KD-CX8aaS-GPU-05',dict(bdf='0000:03:00.0',firmware='other')))

    def test_units_and_flat_outbound(self):
        self.fixture()
        q,links,ports=audit(self.root)
        self.assertEqual((len(q),len(links),len(ports)),(8,16,16))
        self.assertTrue(all(x['status']=='ok' for x in q))
        self.assertEqual(links[0]['in_payload_GB_s'],2)
        self.assertIsNone(links[0]['out_payload_GB_s'])
        self.assertEqual(ports[0]['rx_GB_s'],3)
        self.assertEqual(ports[0]['tx_GB_s'],1)

    def test_dropped_or_duplicate_sample(self):
        file=self.fixture()
        file.write_text(file.read_text().replace('2,2000000,1,','3,2000000,1,'))
        self.assertEqual(audit(self.root)[0][0]['status'],'sequence')

    def test_device_skipped(self):
        self.fixture()
        file=self.root/'head/events.jsonl'
        file.write_text(file.read_text().replace('[1, 3, 0, 1,','[1, 3, 1, 1,'))
        self.assertEqual(audit(self.root)[0][0]['status'],'sequence')

    def test_timestamp_gap(self):
        file=self.fixture()
        file.write_text(file.read_text().replace('2,2000000,1,','2,3000000,1,'))
        self.assertIn('period',audit(self.root)[0][0]['status'])

    def test_reset_and_invalid_timestamps(self):
        self.assertIsNone(rates([3,1],[10])[0])
        self.assertIsNone(rates([1,5],[0])[0])

    def test_pcie_total_rollover_and_suspicious_resets(self):
        a=unwrap_total([4288923782,2569420],[1000700])
        self.assertEqual(a[1]-a[0],2**32+2569420-4288923782)
        self.assertIsNone(unwrap_total([1500000,0],[1000700]))
        self.assertIsNone(unwrap_total([2**32-15,10],[2400000]))
        self.assertIsNone(unwrap_total([2**32,10],[1000700]))

    def test_payload_wrap_requires_boundary(self):
        a=unwrap_total([549739928832,13257344],[1000600],39)
        self.assertEqual(a[1]-a[0],29142400)
        self.assertIsNone(unwrap_total([549739928832,13257344],[1000600]))
        self.assertIsNone(unwrap_total([100000000000,0],[1000000],39))

    def test_missing_adapter_file(self):
        self.fixture().unlink()
        with self.assertRaises(ValueError):
            audit(self.root)

    def test_truncated_csv(self):
        file=self.fixture()
        with file.open('a') as f:
            f.write('3,1,1\n')
        with self.assertRaises(ValueError):
            read_trace(file)

    def test_final_read_on_replay_error_and_control_skip(self):
        class Fake:
            def __init__(self):
                self.events=[]
            def command(self,label):
                self.events.append(label)
        monitor=Fake()
        with server(monitor,self.root):
            with replay(None):
                pass
            with self.assertRaises(RuntimeError):
                with replay('r2'):
                    raise RuntimeError('client')
        self.assertEqual(monitor.events,['r2',None])

if __name__=='__main__':
    unittest.main()
