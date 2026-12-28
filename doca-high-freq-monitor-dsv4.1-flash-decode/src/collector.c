// One process and one DOCA Diag context per physical CX8. Use PF0 only.
#include <doca_dev.h>
#include <doca_telemetry_diag.h>
#include <errno.h>
#include <inttypes.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <time.h>
#include <unistd.h>

enum { FIELDS=8, CAP=1024, PERIOD=1000000, POLL_NS=500000000 };
static struct doca_telemetry_diag *diag;
static uint64_t ids[FIELDS];
static uint8_t *buf;
static uint32_t size;
static FILE *out, *anchors;
static int active;
static uint64_t rows, skipped, polls, start_ns;


static uint64_t ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
static int ok(doca_error_t rc,const char *call) {
    if (rc==DOCA_SUCCESS) return 1;
    fprintf(stderr,"%s failed: %s\n",call,doca_error_get_descr(rc));
    return 0;
}
#define CHECK(call) do { if(!ok((call),#call)) return 1; } while(0)
#define SET(k,v) CHECK(doca_telemetry_diag_set_##k(diag,v))

static int begin(unsigned cycle) {
    uint64_t bad=0, period=0;
    char name[64];
    snprintf(name,sizeof(name),"%04u.csv",cycle);
    out=fopen(name,"wx");
    if (!out) { perror(name); return 1; }
    snprintf(name,sizeof(name),"%04u.anchors",cycle);
    anchors=fopen(name,"wx");
    if (!anchors) { perror(name); return 1; }
    fputs("sample_id,query_begin_ns,query_end_ns\n",anchors);
    fputs("sample_id,start_rtc_ns,skew_ns,"
          "link0_pcie_link_inbound_bytes,link0_pcie_link_outbound_bytes,"
          "link1_pcie_link_inbound_bytes,link1_pcie_link_outbound_bytes,"
          "port0_rx_bytes,port0_tx_bytes,port1_rx_bytes,port1_tx_bytes\n",out);
    SET(output_format, DOCA_TELEMETRY_DIAG_OUTPUT_FORMAT_1);
    SET(sample_period, PERIOD);
    SET(log_max_num_samples, 10);
    SET(max_num_data_ids,FIELDS);
    SET(sync_mode,DOCA_TELEMETRY_DIAG_SYNC_MODE_NO_SYNC);
    SET(sample_mode,DOCA_TELEMETRY_DIAG_SAMPLE_MODE_REPETITIVE);
    SET(data_clear,0);
    SET(data_timestamp_source,DOCA_TELEMETRY_DIAG_TIMESTAMP_SOURCE_RTC);
    CHECK(doca_telemetry_diag_apply_config(diag));
    active=1;
    for(unsigned i=0;i<FIELDS;i++) CHECK(doca_telemetry_diag_check_data_id(diag,ids[i]));
    CHECK(doca_telemetry_diag_apply_counters_list_by_id(diag,ids,FIELDS,&bad));
    CHECK(doca_telemetry_diag_start(diag));
    start_ns=ns();
    CHECK(doca_telemetry_diag_get_sample_period(diag,&period));
    CHECK(doca_telemetry_diag_get_sample_size(diag,&size));
    if(size<sizeof(doca_telemetry_diag_data_sample_format_1)+8*FIELDS || size%8) return 1;
    buf=calloc(CAP,size);
    if(!buf) return 1;
    rows=skipped=polls=0;
    printf("READY %u %"PRIu64" %"PRIu64"\n",cycle,period,start_ns);
    return 0;
}
static int drain(void) {
    uint32_t n=0;
    uint64_t before=ns();
    doca_error_t rc=doca_telemetry_diag_query_counters(diag,buf,CAP,&n);
    uint64_t after=ns();
    if(rc==DOCA_ERROR_SKIPPED) skipped++;
    else if(rc==DOCA_ERROR_AGAIN) return 0;
    else CHECK(rc);
    if(n>CAP) return 1;
    polls++;
    for(unsigned i=0;i<n;i++) {
        const doca_telemetry_diag_data_sample_format_1 *s=(const void *)(buf+(size_t)i*size);
        uint64_t t=s->earliest_data_timestamp_h*UINT64_C(1000000000)+s->earliest_data_timestamp_l;
        uint32_t skew=(s->latest_data_timestamp_l+1000000000U-s->earliest_data_timestamp_l)%1000000000U;
        fprintf(out,"%u,%"PRIu64",%u",s->sample_id,t,skew);
        for(unsigned j=0;j<FIELDS;j++) fprintf(out,",%"PRIu64,s->data_value[j]);
        fputc('\n',out);
        if(i+1==n) fprintf(anchors,"%u,%"PRIu64",%"PRIu64"\n",s->sample_id,before,after);
    }
    rows+=n;
    return ferror(out)!=0 || ferror(anchors)!=0;
}
static int loop(sigset_t *set) {
    unsigned cycle=0;
    uint64_t deadline=0;
    puts("IDLE");
    for(;;) {
        uint64_t now=ns(), remaining=deadline>now?deadline-now:0;
        struct timespec wait={remaining/1000000000,remaining%1000000000};
        int sig=sigtimedwait(set,NULL,active?&wait:NULL);
        if(sig<0 && errno==EINTR) continue;
        if(sig<0 && errno==EAGAIN && active) {
            if(drain()) return 1;
            do {deadline+=POLL_NS;} while(deadline<=ns());
        } else if(sig==SIGUSR1 && !active) {
            if(begin(++cycle)) return 1;
            deadline=start_ns+POLL_NS;
        } else if(sig==SIGUSR2 || sig==SIGTERM || sig==SIGINT) {
            if(active) {
                if(drain()) return 1;
                uint64_t end=ns();
                CHECK(doca_telemetry_diag_stop(diag));
                active=0;
                int err=fclose(out);
                out=NULL;
                err|=fclose(anchors);
                anchors=NULL;
                free(buf);buf=NULL;
                if(err) return 1;
                printf("DONE %u %"PRIu64" %"PRIu64" %"PRIu64" %"PRIu64"\n",cycle,rows,skipped,polls,end);
            }
            if(sig!=SIGUSR2) return 0;
        } else return 1;
    }
}
int main(int argc,char **argv) {
    if(argc!=4) {
        fprintf(stderr,"usage: collector PF0_BDF DPN0 DPN1\n");
        return 2;
    }
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set,SIGUSR1);sigaddset(&set,SIGUSR2);sigaddset(&set,SIGTERM);sigaddset(&set,SIGINT);
    if(sigprocmask(SIG_BLOCK,&set,NULL) || prctl(PR_SET_PDEATHSIG,SIGTERM) || getppid()==1) return 1;
    setvbuf(stdout,NULL,_IOLBF,0);
    // Two GPU-facing DPNs, then two firmware-local network ports, in CSV order.
    for(unsigned i=0;i<2;i++) {
        char *end;
        uint64_t dpn=strtoull(argv[i+2],&end,0);
        if(!*argv[i+2] || *end || dpn>0xffffff) {
            fprintf(stderr,"Invalid PCIe DPN: %s\n",argv[i+2]);
            return 2;
        }
        ids[2*i]   = UINT64_C(0x1160000100000000) | dpn;
        ids[2*i+1] = UINT64_C(0x1160000200000000) | dpn;
        ids[4+2*i] = UINT64_C(0x1020000100000000) | i;
        ids[5+2*i] = UINT64_C(0x1140000100000000) | i;
    }
    struct doca_devinfo **list=NULL;
    struct doca_dev *dev=NULL;
    uint32_t n=0;
    int status=1;
    CHECK(doca_devinfo_create_list(&list,&n));
    for(unsigned i=0;i<n;i++) {
        uint8_t match=0;
        if(doca_devinfo_is_equal_pci_addr(list[i],argv[1],&match)!=DOCA_SUCCESS || !match) continue;
        if(!ok(doca_dev_open(list[i],&dev),"open")) break;
        if(!ok(doca_telemetry_diag_create(dev,0,&diag),"create")) break;
        status=loop(&set);
        break;
    }
    if(!dev) fprintf(stderr,"Cannot access %s\n",argv[1]);
    if(active) ok(doca_telemetry_diag_stop(diag),"stop");
    if(out) fclose(out);
    if(anchors) fclose(anchors);
    free(buf);
    if(diag && !ok(doca_telemetry_diag_destroy(diag),"destroy")) status=1;
    if(dev && !ok(doca_dev_close(dev),"close")) status=1;
    doca_devinfo_destroy_list(list);
    return status;
}
