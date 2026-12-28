// Self-connected RoCE queue pair. Only the temporary buffers in this process are accessible.
// Linux, NVIDIA peer memory module, CUDA runtime and libibverbs.
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <infiniband/verbs.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define REQUIRE(expr) do { if (!(expr)) { fprintf(stderr, "Failed: %s at line %d\n", #expr, __LINE__); exit(1); } } while(0)
#define CUDA(call) do { cudaError_t rc = (call); if (rc != cudaSuccess) { fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc)); exit(1); } } while(0)
enum { SIZE = 1024*1024 };
static double clock_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9*t.tv_nsec;
}

static void connect_self(struct ibv_qp *qp, union ibv_gid gid, enum ibv_mtu mtu) {
    struct ibv_qp_attr a = {.qp_state=IBV_QPS_INIT, .port_num=1, .qp_access_flags=IBV_ACCESS_REMOTE_WRITE};
    REQUIRE(!ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS));
    a.qp_state=IBV_QPS_RTR;
    a.path_mtu=mtu;
    a.dest_qp_num=qp->qp_num;
    a.ah_attr.is_global=1;
    a.ah_attr.port_num=1;
    a.ah_attr.grh.dgid=gid;
    a.ah_attr.grh.sgid_index=3;
    a.ah_attr.grh.hop_limit=1;
    a.min_rnr_timer=12;
    REQUIRE(!ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER));
    a.qp_state=IBV_QPS_RTS;
    a.timeout=14;
    a.retry_cnt=2;
    a.rnr_retry=2;
    REQUIRE(!ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                            IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC));
}

static void copy_block(struct ibv_qp *qp, struct ibv_mr *src, struct ibv_mr *dst, unsigned bytes) {
    struct ibv_sge sg = {.addr=(uintptr_t)src->addr, .length=bytes, .lkey=src->lkey};
    struct ibv_send_wr wr = {.sg_list=&sg, .num_sge=1, .opcode=IBV_WR_RDMA_WRITE,
        .send_flags=IBV_SEND_SIGNALED, .wr.rdma={.remote_addr=(uintptr_t)dst->addr, .rkey=dst->rkey}};
    struct ibv_send_wr *bad;
    REQUIRE(!ibv_post_send(qp,&wr,&bad));
    struct ibv_wc wc;
    double until=clock_s()+1;
    int n;
    while (!(n=ibv_poll_cq(qp->send_cq,1,&wc))) REQUIRE(clock_s()<until);
    REQUIRE(n==1);
    if (wc.status != IBV_WC_SUCCESS) {
        fprintf(stderr,"Completion: %s\n",ibv_wc_status_str(wc.status));
        exit(1);
    }
}

int main(int argc, char **argv) {
    REQUIRE(argc==3);
    const char *bus=argv[2];
    int device;
    CUDA(cudaDeviceGetByPCIBusId(&device,bus));
    CUDA(cudaSetDevice(device));
    void *gpu=NULL;
    unsigned char *host=NULL;
    REQUIRE(!posix_memalign((void **)&host,65536,SIZE));
    memset(host,0,SIZE);
    CUDA(cudaMalloc(&gpu,SIZE));
    unsigned sync=1;
    REQUIRE(cuPointerSetAttribute(&sync,CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,(CUdeviceptr)gpu)==CUDA_SUCCESS);
    CUDA(cudaMemset(gpu,0x37,SIZE));
    CUDA(cudaDeviceSynchronize());
    struct ibv_device **list=ibv_get_device_list(NULL);
    REQUIRE(list);
    struct ibv_context *ctx=NULL;
    for (int i=0;list[i];++i)
        if (!strcmp(ibv_get_device_name(list[i]),argv[1])) ctx=ibv_open_device(list[i]);
    REQUIRE(ctx);
    ibv_free_device_list(list);
    union ibv_gid gid;
    struct ibv_port_attr port;
    REQUIRE(!ibv_query_port(ctx,1,&port) && port.state==IBV_PORT_ACTIVE);
    REQUIRE(!ibv_query_gid(ctx,1,3,&gid) && gid.global.interface_id!=0);
    struct ibv_pd *pd=ibv_alloc_pd(ctx);
    struct ibv_cq *cq=ibv_create_cq(ctx,8,NULL,NULL,0);
    REQUIRE(pd && cq);
    struct ibv_qp_init_attr init={.send_cq=cq,.recv_cq=cq,.qp_type=IBV_QPT_RC,
        .cap={.max_send_wr=4,.max_recv_wr=4,.max_send_sge=1,.max_recv_sge=1}};
    struct ibv_qp *qp=ibv_create_qp(pd,&init);
    REQUIRE(qp);
    int access=IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    struct ibv_mr *h=ibv_reg_mr(pd,host,SIZE,access), *g=ibv_reg_mr(pd,gpu,SIZE,access);
    REQUIRE(h && g);
    connect_self(qp,gid,port.active_mtu);
    copy_block(qp,g,h,SIZE);
    REQUIRE(host[0]==0x37 && host[SIZE-1]==0x37);
    memset(host,0x5a,SIZE);
    copy_block(qp,h,g,SIZE);
    memset(host,0,SIZE);
    CUDA(cudaMemcpy(host,gpu,SIZE,cudaMemcpyDeviceToHost));
    for (unsigned i=0;i<SIZE;++i) REQUIRE(host[i]==0x5a);
    // Warm up and verify the self-connected QP before opening any capture.
    setvbuf(stdout,NULL,_IOLBF,0);
    puts("READY");
    char cmd;
    unsigned bytes, reps;
    while (scanf(" %c %u %u", &cmd,&bytes,&reps)==3) {
        REQUIRE((cmd=='I' || cmd=='O') && bytes>0 && bytes<=SIZE && reps>0 && reps<=262144);
        for(unsigned i=0;i<reps;i++) {
            if(cmd=='I') copy_block(qp,g,h,bytes);
            else copy_block(qp,h,g,bytes);
        }
        printf("DONE %u %u\n",bytes,reps);
    }
    ibv_destroy_qp(qp);
    ibv_dereg_mr(h);
    ibv_dereg_mr(g);
    ibv_destroy_cq(cq);
    ibv_dealloc_pd(pd);
    ibv_close_device(ctx);
    CUDA(cudaFree(gpu));
    free(host);
    return 0;
}
