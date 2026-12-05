#include <map>
#include <vector>
#include <cstdint>
#include "ARGEdit.hpp"
#include "ARGraph.hpp"
#include "NodeClassifier.hpp"
#include "VF3NodeSorter.hpp"
#include "VF3SubState.hpp"
#include "MatchingEngine.hpp"

using namespace vflib;

extern "C" {
    void* create_graph(int n, const int32_t* nl, int m, const int32_t* es, const int32_t* ed, const int32_t* el) {
        ARGEdit<int32_t, int32_t> ed_graph;
        for (int i = 0; i < n; ++i) {
            int32_t attr = nl[i];
            ed_graph.InsertNode(attr);
        }
        for (int i = 0; i < m; ++i) {
            int32_t e_attr = el[i];
            ed_graph.InsertEdge(es[i], ed[i], e_attr);
            ed_graph.InsertEdge(ed[i], es[i], e_attr);
        }
        auto* g = new ARGraph<int32_t, int32_t>(&ed_graph);
        return (void*)g;
    }

    void free_graph(void* g_ptr) {
        delete static_cast<ARGraph<int32_t, int32_t>*>(g_ptr);
    }

    void batch_match_vf3(void* query_ptr, void** target_ptrs, int num_targets, int32_t* results) {
        auto* q = static_cast<ARGraph<int32_t, int32_t>*>(query_ptr);
        
        NodeClassifier<int32_t, int32_t> classifier(q);
        std::vector<uint32_t> class_patt = classifier.GetClasses();
        uint32_t classes_count = classifier.CountClasses();

        VF3NodeSorter<int32_t, int32_t, SubIsoNodeProbability<int32_t, int32_t>> sorter(q);
        std::vector<nodeID_t> sorted_nodes = sorter.SortNodes(q);

        for (int i = 0; i < num_targets; ++i) {
            auto* t = static_cast<ARGraph<int32_t, int32_t>*>(target_ptrs[i]);
            if (q->NodeCount() > t->NodeCount() || q->EdgeCount() > t->EdgeCount()) {
                results[i] = 0;
                continue;
            }
            NodeClassifier<int32_t, int32_t> t_classifier(t, classifier);
            std::vector<uint32_t> class_targ = t_classifier.GetClasses();

            MatchingEngine<VF3SubState<int32_t, int32_t, int32_t, int32_t>> engine(true);
            VF3SubState<int32_t, int32_t, int32_t, int32_t> s0(
                q, t, class_patt.data(), class_targ.data(), classes_count, sorted_nodes.data()
            );
            engine.FindAllMatchings(s0);
            results[i] = (engine.GetSolutionsCount() > 0) ? 1 : 0;
        }
    }
}
