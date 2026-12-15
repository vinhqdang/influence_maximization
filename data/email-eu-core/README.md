# email-Eu-core

- **Source**: SNAP, https://snap.stanford.edu/data/email-Eu-core.html
- **Files**: `email-Eu-core.txt` (directed email edges, 25,571 lines) and
  `email-Eu-core-department-labels.txt` (node id, department id; 42 departments),
  downloaded from https://snap.stanford.edu/data/email-Eu-core.txt.gz and
  https://snap.stanford.edu/data/email-Eu-core-department-labels.txt.gz.
- **Citations**: H. Yin, A. R. Benson, J. Leskovec, D. F. Gleich, "Local
  Higher-order Graph Clustering," KDD 2017; J. Leskovec, J. Kleinberg,
  C. Faloutsos, "Graph Evolution: Densification and Shrinking Diameters," ACM
  TKDD 2007.
- **SHA-256**:
  - `email-Eu-core.txt`: 23e0ca0bce21a053025e78f7e9691ac9210ae806a0689bd5edff3c3bac572d4c
  - `email-Eu-core-department-labels.txt`: 91a089f21ee35eb224066456fa5322c8ad57c0f07b2da7a58a3220c72b5d54b5
- **Use here**: loaded with `im_lab.graphs.load_edge_list_graph` (undirected
  collapse, self-loops removed, largest connected component: 986 nodes,
  16,064 undirected edges = 32,128 directed arcs). Fairness groups are the real
  department labels: the six largest departments are separate groups and all
  other departments form one residual group.

- **Terms of use**: the SNAP dataset page states no license; SNAP asks that
  users cite the dataset (the citation above). Checked 2026-12-15.
