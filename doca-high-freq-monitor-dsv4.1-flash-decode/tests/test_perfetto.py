"""Native protobuf export tests using synthetic, independently clocked adapters."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
import test_monitor

try:
    from export_perfetto import align, export, pb
except ModuleNotFoundError:
    pb = None


@skipUnless(pb,'install requirements-perfetto.txt for native export tests')
class TestPerfetto(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        test_monitor.TestMonitor.fixture(self)

    def test_archive(self):
        with patch('export_perfetto.total_factor',return_value=4):
            replay, = export(self.root)
        self.assertEqual(replay['alignment'],'relative start')
        raw = (self.root/'perfetto'/replay['file']).read_bytes()
        trace = pb.Trace.FromString(raw)
        tracks = {p.track_descriptor.uuid:p.track_descriptor.name for p in trace.packet
                  if p.HasField('track_descriptor') and p.track_descriptor.HasField('counter')}
        values = [(p.timestamp,tracks[p.track_event.track_uuid],p.track_event.double_counter_value)
                  for p in trace.packet if p.track_event.type==pb.TrackEvent.TYPE_COUNTER]
        self.assertEqual(len(set(tracks.values())),64)
        self.assertEqual(len(values),128)
        self.assertIn((0,'worker R15 GPU7 PCIe RX (GB/s)',0.000004),values)
        self.assertIn((1000000,'head pf1 port 1 NIC RX (GB/s)',3.0),values)
        self.assertEqual([r[0] for r in values],[0]*64+[1000000]*64)

    def test_health_and_calibration(self):
        with self.assertRaisesRegex(ValueError,'no PCIe calibration'):
            export(self.root)
        path = self.root/'worker/events.jsonl'
        path.write_text(path.read_text().replace('[1, 3, 0, 1,','[1, 3, 1, 1,'))
        with self.assertRaisesRegex(ValueError,'healthy captures'):
            export(self.root)
        self.assertFalse(list(self.root.rglob('*.pftrace')))

    def test_clock_metadata(self):
        commands = [dict(worker_clock=dict(offset_ns=500000000,rtt_ns=30000))]*2
        ready = dict(pf0=[1,1000000,9000000])
        path = self.root/'worker/pf0/0001.csv'
        cols = [[0,1,2],[600000000,601000000,602000000],[0,0,0]]
        anchors = path.with_suffix('.anchors')
        anchors.write_text('sample_id,query_begin_ns,query_end_ns\n1,10500000,10700000\n')
        with self.assertRaisesRegex(ValueError,'Missing anchor'):
            align(path,cols,ready,'pf0','worker',commands)
        with anchors.open('a') as f:
            f.write('2,11500000,11700000\n')
        t = align(path,cols,ready,'pf0','worker',commands)
        self.assertEqual(t['first_ns'],509100000)
        self.assertEqual(t['host_half_rtt_ns'],15000)
        self.assertEqual(t['half_width_ns'],600000)
        self.assertEqual(t['bracket_gap_ns'],0)
