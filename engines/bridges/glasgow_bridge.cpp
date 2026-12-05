#include <vector>
#include <string>
#include <cstdint>
#include <memory>
#include <gss/formats/input_graph.hh>
#include <gss/homomorphism.hh>
#include <gss/restarts.hh>

using namespace gss;

extern "C" {
    void* create_graph(int n, const int32_t* nl, int m, const int32_t* es, const int32_t* ed, const int32_t* el) {
        auto* g = new InputGraph(n, true, true, false);
        for (int i = 0; i < n; ++i) {
            g->set_vertex_label(i, std::to_string(nl[i]));
        }
        for (int i = 0; i < m; ++i) {
            g->add_edge(es[i], ed[i], std::to_string(el[i]));
        }
        return (void*)g;
    }

    void free_graph(void* g_ptr) {
        delete static_cast<InputGraph*>(g_ptr);
    }

    void batch_match_glasgow(void* query_ptr, void** target_ptrs, int num_targets, int32_t* results) {
        const auto* q = static_cast<const InputGraph*>(query_ptr);
        for (int i = 0; i < num_targets; ++i) {
            const auto* t = static_cast<const InputGraph*>(target_ptrs[i]);
            if (q->size() > t->size() || q->number_of_directed_edges() > t->number_of_directed_edges()) {
                results[i] = 0;
                continue;
            }
            HomomorphismParams params;
            params.induced = false;
            params.count_solutions = false;
            params.restarts_schedule = std::make_unique<LubyRestartsSchedule>(LubyRestartsSchedule::default_multiplier);
            params.timeout = std::make_shared<Timeout>(std::chrono::seconds(10));
            params.start_time = std::chrono::steady_clock::now();

            auto res = solve_homomorphism_problem(*q, *t, params);
            results[i] = (!res.mapping.empty()) ? 1 : 0;
        }
    }
}
