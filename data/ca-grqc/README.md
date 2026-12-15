# ca-GrQc

- **Source**: SNAP, https://snap.stanford.edu/data/ca-GrQc.html
- **File**: `ca-GrQc.txt` (arXiv General Relativity co-authorship network),
  downloaded from https://snap.stanford.edu/data/ca-GrQc.txt.gz.
- **Citation**: J. Leskovec, J. Kleinberg, C. Faloutsos, "Graph Evolution:
  Densification and Shrinking Diameters," ACM TKDD 2007.
- **SHA-256** (`ca-GrQc.txt`): f8ce6e931e068b878044b783da99ef603f566c87bcbce7991cd53720879f1660
- **Use here**: loaded with `im_lab.graphs.load_edge_list_graph` (largest
  connected component: 4,158 nodes, 13,422 undirected edges = 26,844 directed
  arcs). No demographic labels exist; fairness groups are detected communities
  (greedy modularity), with communities below a size threshold merged into one
  residual group, as for the ego-Facebook graphs.

- **Terms of use**: the SNAP dataset page states no license; SNAP asks that
  users cite the dataset (the citation above). Checked 2026-12-15.
