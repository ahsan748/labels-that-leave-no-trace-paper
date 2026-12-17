/* Minimal TLS 1.3 client/server for the PQC testbed (OpenSSL 3.5).
 *
 * Application protocol (inside TLS): repeated rounds of
 *   client -> server : 8-byte header [u32 upload_len][u32 resp_len] + upload_len bytes
 *   server -> client : resp_len bytes
 * header 0/0 ends the session; both sides then send close_notify.
 *
 * server: tlsapp srv PORT CERT KEY CHAIN|- GROUPS MINVER MAXVER
 * client: tlsapp cli HOST PORT CAFILE GROUPS MINVER MAXVER ROUNDS
 *    ROUNDS = "u:r:think_ms,u:r:think_ms,..."
 * client prints one JSON line: outcome, version, group, cipher, sigalg, handshake_ms, total_ms
 */
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <openssl/err.h>
#include <openssl/ssl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static unsigned char BUF[1 << 16];

static double now_ms(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static int ver(const char *s) {
    if (!strcmp(s, "1.2")) return TLS1_2_VERSION;
    if (!strcmp(s, "1.3")) return TLS1_3_VERSION;
    return 0;
}
static int rd(SSL *s, unsigned char *b, int n) {
    int got = 0;
    while (got < n) { int r = SSL_read(s, b + got, n - got); if (r <= 0) return -1; got += r; }
    return got;
}
static int wr(SSL *s, const unsigned char *b, int n) {
    int put = 0;
    while (put < n) { int r = SSL_write(s, b + put, n - put); if (r <= 0) return -1; put += r; }
    return put;
}
static int send_n(SSL *s, unsigned int n) {
    while (n) { unsigned int k = n > sizeof(BUF) ? sizeof(BUF) : n; if (wr(s, BUF, k) < 0) return -1; n -= k; }
    return 0;
}
static int recv_n(SSL *s, unsigned int n) {
    while (n) { unsigned int k = n > sizeof(BUF) ? sizeof(BUF) : n; if (rd(s, BUF, k) < 0) return -1; n -= k; }
    return 0;
}
static void set_timeouts(int fd, int sec) {
    struct timeval tv = {sec, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
}

static int server(int argc, char **argv) {
    if (argc < 9) { fprintf(stderr, "usage\n"); return 2; }
    int port = atoi(argv[2]);
    SSL_CTX *ctx = SSL_CTX_new(TLS_server_method());
    SSL_CTX_set_min_proto_version(ctx, ver(argv[7]));
    SSL_CTX_set_max_proto_version(ctx, ver(argv[8]));
    if (SSL_CTX_use_certificate_file(ctx, argv[3], SSL_FILETYPE_PEM) != 1 ||
        SSL_CTX_use_PrivateKey_file(ctx, argv[4], SSL_FILETYPE_PEM) != 1) { ERR_print_errors_fp(stderr); return 1; }
    if (strcmp(argv[5], "-") && SSL_CTX_use_certificate_chain_file(ctx, argv[5]) != 1) { ERR_print_errors_fp(stderr); return 1; }
    if (strcmp(argv[5], "-")) { /* chain file = leaf + intermediates; reload key after chain */
        SSL_CTX_use_PrivateKey_file(ctx, argv[4], SSL_FILETYPE_PEM);
    }
    if (SSL_CTX_set1_groups_list(ctx, argv[6]) != 1) { ERR_print_errors_fp(stderr); return 1; }
    SSL_CTX_set_session_cache_mode(ctx, SSL_SESS_CACHE_OFF);
    SSL_CTX_set_num_tickets(ctx, 0);
    int ls = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a = {0}; a.sin_family = AF_INET; a.sin_port = htons(port); a.sin_addr.s_addr = INADDR_ANY;
    if (bind(ls, (void *)&a, sizeof a) || listen(ls, 64)) { perror("bind"); return 1; }
    signal(SIGPIPE, SIG_IGN);
    fprintf(stderr, "READY %d\n", port); fflush(stderr);
    for (;;) {
        int fd = accept(ls, NULL, NULL); if (fd < 0) continue;
        set_timeouts(fd, 20);
        SSL *s = SSL_new(ctx); SSL_set_fd(s, fd);
        if (SSL_accept(s) == 1) {
            unsigned char h[8];
            while (rd(s, h, 8) == 8) {
                unsigned int up = ntohl(*(unsigned int *)h), rs = ntohl(*(unsigned int *)(h + 4));
                if (!up && !rs) break;
                if (recv_n(s, up) < 0 || send_n(s, rs) < 0) break;
            }
            SSL_shutdown(s);
        }
        SSL_free(s); close(fd);
    }
}

static int client(int argc, char **argv) {
    if (argc < 9) { fprintf(stderr, "usage\n"); return 2; }
    double t0 = now_ms(), th = -1;
    SSL_CTX *ctx = SSL_CTX_new(TLS_client_method());
    SSL_CTX_set_min_proto_version(ctx, ver(argv[6]));
    SSL_CTX_set_max_proto_version(ctx, ver(argv[7]));
    SSL_CTX_load_verify_locations(ctx, argv[4], NULL);
    SSL_CTX_set_verify(ctx, SSL_VERIFY_PEER, NULL);
    SSL_CTX_set_session_cache_mode(ctx, SSL_SESS_CACHE_OFF);
    if (SSL_CTX_set1_groups_list(ctx, argv[5]) != 1) { ERR_print_errors_fp(stderr); return 1; }
    signal(SIGPIPE, SIG_IGN);
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    set_timeouts(fd, 20);
    struct sockaddr_in a = {0}; a.sin_family = AF_INET; a.sin_port = htons(atoi(argv[3]));
    inet_pton(AF_INET, argv[2], &a.sin_addr);
    const char *outcome = "Success";
    if (connect(fd, (void *)&a, sizeof a)) { printf("{\"outcome\":\"ConnectFail\"}\n"); return 0; }
    SSL *s = SSL_new(ctx); SSL_set_fd(s, fd);
    SSL_set_tlsext_host_name(s, "server.testbed");
    int hs = SSL_connect(s);
    th = now_ms() - t0;
    char errbuf[256] = "";
    if (hs != 1) {
        outcome = "HandshakeFailure";
        ERR_error_string_n(ERR_peek_last_error(), errbuf, sizeof errbuf);
    } else {
        for (int i = 0; i < 65536; i++) BUF[i] = (unsigned char)(rand());
        char *spec = strdup(argv[8]), *save = NULL;
        for (char *tok = strtok_r(spec, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
            unsigned int up = 0, rs = 0, think = 0;
            sscanf(tok, "%u:%u:%u", &up, &rs, &think);
            if (think) usleep(think * 1000);
            unsigned char h[8]; *(unsigned int *)h = htonl(up); *(unsigned int *)(h + 4) = htonl(rs);
            if (wr(s, h, 8) < 0 || send_n(s, up) < 0 || recv_n(s, rs) < 0) { outcome = "Incomplete"; break; }
        }
        if (!strcmp(outcome, "Success")) { unsigned char h[8] = {0}; wr(s, h, 8); }
        SSL_shutdown(s);
    }
    const char *g = SSL_get0_group_name(s);
    int nid = 0; SSL_get_peer_signature_type_nid(s, &nid);
    const char *sig = NULL; SSL_get0_peer_signature_name(s, &sig);
    struct sockaddr_in la; socklen_t ll = sizeof la; getsockname(fd, (void *)&la, &ll);
    printf("{\"sport\":%d,\"outcome\":\"%s\",\"version\":\"%s\",\"group\":\"%s\",\"cipher\":\"%s\",\"sigalg\":\"%s\","
           "\"handshake_ms\":%.3f,\"total_ms\":%.3f,\"err\":\"%s\"}\n",
           ntohs(la.sin_port), outcome, SSL_get_version(s), g ? g : "", SSL_get_cipher_name(s) ? SSL_get_cipher_name(s) : "",
           sig ? sig : "", th, now_ms() - t0, errbuf);
    SSL_free(s); close(fd);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "srv")) return server(argc, argv);
    if (argc > 1 && !strcmp(argv[1], "cli")) { srand(getpid() ^ (unsigned)time(NULL)); return client(argc, argv); }
    fprintf(stderr, "tlsapp srv|cli ...\n"); return 2;
}
