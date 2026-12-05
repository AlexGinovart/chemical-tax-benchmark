#include <vector>
#include <array>
#include <cstdint>
#include <algorithm>
#include <omp.h>

struct MolGraph {
    int n;
    std::vector<int32_t> node_label;
    std::vector<uint64_t> adj_mask;
    std::vector<std::vector<int>> adj;
    std::vector<std::vector<int32_t>> edge_label;
    std::vector<std::array<uint8_t, 16>> nbr_hist;
    std::array<int, 32> label_hist{};
};

extern "C" {
    void* create_wh_graph(int n, const int32_t* nl, int m, const int32_t* es, const int32_t* ed, const int32_t* el) {
        auto* g = new MolGraph();
        g->n = n;
        g->node_label.assign(nl, nl + n);
        g->adj.resize(n);
        g->edge_label.resize(n);
        g->adj_mask.assign(n, 0ULL);
        g->nbr_hist.resize(n);

        for (int i = 0; i < n; ++i) {
            if (nl[i] >= 0 && nl[i] < 32) g->label_hist[nl[i]]++;
        }
        for (int i = 0; i < m; ++i) {
            int u = es[i], v = ed[i];
            int32_t lbl = el[i];
            g->adj[u].push_back(v);
            g->edge_label[u].push_back(lbl);
            g->adj[v].push_back(u);
            g->edge_label[v].push_back(lbl);
            if (u < 64 && v < 64) {
                g->adj_mask[u] |= (1ULL << v);
                g->adj_mask[v] |= (1ULL << u);
            }
            if (nl[v] >= 0 && nl[v] < 16 && g->nbr_hist[u][nl[v]] < 255) g->nbr_hist[u][nl[v]]++;
            if (nl[u] >= 0 && nl[u] < 16 && g->nbr_hist[v][nl[u]] < 255) g->nbr_hist[v][nl[u]]++;
        }
        return (void*)g;
    }

    void free_wh_graph(void* ptr) {
        delete static_cast<MolGraph*>(ptr);
    }

    static bool match_single_wh(const MolGraph& q, const MolGraph& t) {
        if (q.n > t.n || q.n > 32) return false;

        for (int l = 0; l < 32; ++l) {
            if (q.label_hist[l] > t.label_hist[l]) return false;
        }

        std::array<std::vector<int>, 32> domains;
        std::array<int, 32> order{};
        for (int qi = 0; qi < q.n; ++qi) {
            order[qi] = qi;
            int ql = q.node_label[qi];
            int qdeg = static_cast<int>(q.adj[qi].size());
            for (int ti = 0; ti < t.n; ++ti) {
                if (t.node_label[ti] == ql && static_cast<int>(t.adj[ti].size()) >= qdeg) {
                    bool nbr_ok = true;
                    for (int k = 0; k < 16; ++k) {
                        if (q.nbr_hist[qi][k] > t.nbr_hist[ti][k]) { nbr_ok = false; break; }
                    }
                    if (nbr_ok) domains[qi].push_back(ti);
                }
            }
            if (domains[qi].empty()) return false;
        }

        std::sort(order.begin(), order.begin() + q.n, [&](int a, int b) {
            if (domains[a].size() != domains[b].size())
                return domains[a].size() < domains[b].size();
            return q.adj[a].size() > q.adj[b].size();
        });

        std::array<int, 32> mapping{};
        mapping.fill(-1);
        uint64_t used_mask = 0ULL; uint32_t steps = 0;

        auto dfs = [&](auto& self, int depth) -> bool {
            if (depth == q.n) return true;
            if (++steps > 50000U) return false;
            int u = order[depth];

            for (int v : domains[u]) {
                if (v < 64 && (used_mask & (1ULL << v))) continue;
                if (v >= 64) {
                    bool used = false;
                    for (int d = 0; d < depth; ++d) {
                        if (mapping[order[d]] == v) { used = true; break; }
                    }
                    if (used) continue;
                }

                bool ok = true;
                for (size_t k = 0; k < q.adj[u].size(); ++k) {
                    int u_nb = q.adj[u][k];
                    int v_nb = mapping[u_nb];
                    if (v_nb == -1) continue;

                    int32_t req_el = q.edge_label[u][k];
                    if (v < 64 && v_nb < 64) {
                        if (!(t.adj_mask[v] & (1ULL << v_nb))) { ok = false; break; }
                    }
                    bool edge_found = false;
                    for (size_t tk = 0; tk < t.adj[v].size(); ++tk) {
                        if (t.adj[v][tk] == v_nb && t.edge_label[v][tk] == req_el) {
                            edge_found = true;
                            break;
                        }
                    }
                    if (!edge_found) { ok = false; break; }
                }

                if (ok) {
                    mapping[u] = v;
                    if (v < 64) used_mask |= (1ULL << v);
                    if (self(self, depth + 1)) return true;
                    if (v < 64) used_mask &= ~(1ULL << v);
                    mapping[u] = -1;
                }
            }
            return false;
        };

        return dfs(dfs, 0);
    }

    void batch_match_whitehouse(void* q_ptr, void** t_ptrs, int num_targets, int32_t* results) {
        const auto* q = static_cast<const MolGraph*>(q_ptr);
        #pragma omp parallel for schedule(dynamic, 64)
        for (int i = 0; i < num_targets; ++i) {
            const auto* t = static_cast<const MolGraph*>(t_ptrs[i]);
            results[i] = match_single_wh(*q, *t) ? 1 : 0;
        }
    }
}
