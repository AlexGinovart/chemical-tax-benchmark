#include <vector>
#include <array>
#include <cstdint>
#include <algorithm>
#include <sycl/sycl.hpp>
#include <sigmo.hpp>

using namespace sigmo;

CSRGraph make_csr(int n, const int32_t* nl, int m, const int32_t* es, const int32_t* ed) {
    std::vector<std::vector<types::col_index_t>> adj(n);
    for (int i = 0; i < m; ++i) {
        adj[es[i]].push_back(ed[i]);
        adj[ed[i]].push_back(es[i]);
    }
    std::vector<types::row_offset_t> row_offsets(n + 1, 0);
    std::vector<types::col_index_t> col_indices;
    std::vector<types::label_t> edge_labels;
    for (int i = 0; i < n; ++i) {
        std::sort(adj[i].begin(), adj[i].end());
        row_offsets[i + 1] = row_offsets[i] + adj[i].size();
        for (auto nb : adj[i]) {
            col_indices.push_back(nb);
            edge_labels.push_back(1);
        }
    }
    std::vector<types::label_t> node_labels(n);
    for (int i = 0; i < n; ++i) {
        node_labels[i] = static_cast<types::label_t>(nl[i]);
    }
    return CSRGraph(row_offsets, col_indices, node_labels, edge_labels, n);
}

struct SigmoBatchContext {
    sycl::queue queue;
    DeviceBatchedCSRGraph device_data;
    signature::Signature<> signatures;

    SigmoBatchContext(sycl::queue q, std::vector<CSRGraph>& data_graphs)
        : queue(q),
          device_data(createDeviceCSRGraph(queue, data_graphs)),
          signatures(queue, device_data.total_nodes, 64) {
        signatures.generateDataSignatures(device_data);
        queue.wait_and_throw();
        signatures.refineDataSignatures(device_data, 1);
        queue.wait_and_throw();
    }
};

extern "C" {
    void* create_sigmo_context(
        int num_graphs, const int32_t* node_counts, const int32_t* all_nl,
        const int32_t* edge_counts, const int32_t* all_es, const int32_t* all_ed
    ) {
        sycl::queue q{sycl::default_selector_v};
        std::vector<CSRGraph> graphs;
        graphs.reserve(num_graphs);
        size_t n_off = 0, e_off = 0;
        for (int g = 0; g < num_graphs; ++g) {
            int n = node_counts[g];
            int m = edge_counts[g];
            graphs.push_back(make_csr(n, all_nl + n_off, m, all_es + e_off, all_ed + e_off));
            n_off += n;
            e_off += m;
        }
        return (void*)(new SigmoBatchContext(q, graphs));
    }

    void free_sigmo_context(void* ctx_ptr) {
        delete static_cast<SigmoBatchContext*>(ctx_ptr);
    }

    void batch_match_sigmo(
        void* ctx_ptr, int q_n, const int32_t* q_nl, int q_m, const int32_t* q_es, const int32_t* q_ed,
        int32_t* results
    ) {
        auto* ctx = static_cast<SigmoBatchContext*>(ctx_ptr);
        std::vector<CSRGraph> q_vec = { make_csr(q_n, q_nl, q_m, q_es, q_ed) };
        DeviceBatchedCSRGraph dev_q = createDeviceCSRGraph(ctx->queue, q_vec);

        candidates::Candidates cands{ctx->queue, dev_q.total_nodes, ctx->device_data.total_nodes};
        // Inicializa host_candidates con puntero válido para evitar bug en ~Candidates()
        (void)cands.getHostCandidates();

        ctx->signatures.generateQuerySignatures(dev_q);
        ctx->queue.wait_and_throw();
        isomorphism::filter::filterCandidates(ctx->queue, dev_q, ctx->device_data, ctx->signatures, cands);
        ctx->queue.wait_and_throw();

        ctx->signatures.refineQuerySignatures(dev_q, 1);
        ctx->queue.wait_and_throw();
        isomorphism::filter::refineCandidates(ctx->queue, dev_q, ctx->device_data, ctx->signatures, cands);
        ctx->queue.wait_and_throw();

        uint32_t num_data_graphs = ctx->device_data.num_graphs;
        int32_t* d_res = sycl::malloc_shared<int32_t>(num_data_graphs, ctx->queue);
        for (uint32_t i = 0; i < num_data_graphs; ++i) d_res[i] = 0;

        auto d_q = dev_q;
        auto d_t = ctx->device_data;
        auto c_dev = cands.getCandidatesDevice();

        ctx->queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::range<1>(num_data_graphs), [=](sycl::id<1> idx) {
                uint32_t wgid = idx;
                uint32_t start_node = d_t.getPreviousNodes(wgid);
                uint32_t end_node = d_t.getPreviousNodes(wgid + 1);
                uint16_t num_q = d_q.getGraphNodes(0);

                if (num_q > (end_node - start_node) || num_q > 32) return;

                for (uint16_t qi = 0; qi < num_q; ++qi) {
                    bool has_any = false;
                    for (uint32_t cand = start_node; cand < end_node; ++cand) {
                        if (c_dev.contains(qi, cand)) { has_any = true; break; }
                    }
                    if (!has_any) return;
                }

                std::array<uint32_t, 32> mapping{};
                std::array<uint32_t, 32> order{};
                for (uint16_t i = 0; i < num_q; ++i) order[i] = i;

                std::array<isomorphism::join::Stack, 64> stack{};

                for (uint32_t sc = start_node; sc < end_node; ++sc) {
                    if (!c_dev.contains(0, sc)) continue;
                    uint32_t top = 0; uint32_t steps = 0;
                    mapping[0] = sc;
                    stack[top++] = {1, start_node};

                    while (top > 0) {
                        if (++steps > 50000U) { d_res[wgid] = 0; return; }
                        auto frame = stack[top - 1];
                        if (frame.depth == num_q) {
                            d_res[wgid] = 1;
                            return;
                        }
                        uint32_t q_node = frame.depth;
                        uint32_t cand = static_cast<uint32_t>(frame.candidateIdx);
                        if (cand >= end_node) {
                            top--;
                            continue;
                        }
                        stack[top - 1].candidateIdx++;

                        if (!c_dev.contains(q_node, cand)) continue;

                        bool visited = false;
                        for (uint32_t d = 0; d < frame.depth; ++d) {
                            if (mapping[d] == cand) { visited = true; break; }
                        }
                        if (visited) continue;

                        if (isomorphism::join::isValidMapping(cand, frame.depth, order.data(), mapping.data(), d_q, 0, d_t, wgid)) {
                            mapping[q_node] = cand;
                            stack[top++] = {frame.depth + 1, start_node};
                        }
                    }
                }
            });
        }).wait_and_throw();

        for (uint32_t i = 0; i < num_data_graphs; ++i) results[i] = d_res[i];
        sycl::free(d_res, ctx->queue);
        sycl::free(dev_q.graph_offsets, ctx->queue);
        sycl::free(dev_q.row_offsets, ctx->queue);
        sycl::free(dev_q.column_indices, ctx->queue);
        sycl::free(dev_q.node_labels, ctx->queue);
        sycl::free(dev_q.edge_labels, ctx->queue);
    }
}
