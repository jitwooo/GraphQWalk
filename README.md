# GraphQWalk: Learning Structural Node Embeddings via Continuous Quantum Walk

This repository contains the source code and partial experimental data for the paper "GraphQWalk: Learning Structural Node Embeddings via Continuous Quantum Walk".

**Paper Abstract:** Structural node embedding is a fundamental technique for encoding the topology of a graph into low-dimensional vectors. However, many existing methods generate position-dependent embeddings, meaning that structurally similar nodes are represented dissimilarly merely due to their distance in the graph. Furthermore, these approaches often lack interpretability and robustness against structural noise. To address these challenges, this paper introduces GraphQWalk, an interpretable, unsupervised, and position-independent method that leverages the continuous quantum walk to capture structural features. Inspired by quantum physics, GraphQWalk first computes initial node features from the average transition probabilities of a particle in a continuous quantum walk. These features, encoding multi-scale structural information, are then aggregated within multi-hop neighborhoods to incorporate local context. Extensive experiments demonstrate that GraphQWalk effectively captures diverse structural roles, achieving superior robustness and performance over baseline models in downstream tasks from classification to cross-graph alignment.

## Key Contributions

- **Novel Interpretable Framework  Based on Continuous Quantum Walk:** GraphQWalk interprets the embedding process as the average transition probability of a particle, offering a more physically intuitive model than existing methods. Furthermore, its robustness is enhanced by eigenspace mixing, a mechanism inherent to the continuous quantum walk.
- **Multi-scale Structural Information Extraction:** In GraphQWalk, a bandpass filter is applied to observe nodes at various energy levels. Low energy levels reflect global information, while high energy levels capture local features. Furthermore, the neighborhood aggregation mechanism broadens the observational scale, as it shifts the physical interpretation from particle transitions between nodes to those between regions.
- **Theoretical and Empirical Robustness Analysis:** The theoretical analysis of GraphQWalk's robustness draws a direct parallel to perturbation theory.  The $\text{sinc}(T(\lambda_2-\lambda_1))$ term in GraphQWalk is analogous to the behavior of eigenspaces under structural perturbations, which explains the model's inherent robustness. Furthermore, this theoretical foundation is substantiated by visualization and quantitative results.
- **Comprehensive Performance Evaluation:** A thorough analysis of key model parameters is conducted. The performance of GraphQWalk is then systematically evaluated on synthetic and real-world datasets in both single-graph and cross-graph scenarios. Collectively, these experiments demonstrate the superior effectiveness of GraphQWalk, particularly in cross-graph scenarios.

## Repository Structure

```
├── data/                  # Datasets used in the paper
│   ├── graph/
│   └── semb_labels/
├── experiment/            # Scripts and notebooks to reproduce experiments
│   ├── 1-eigenmixing.ipynb
│   ├── 2-intrinsic_evaluation.py
│   ├── 3-single_graph_equivalence.ipynb
│   ├── 4-single_graph_similarity.ipynb
│   ├── 5-k_truncation.py
│   └── 6-multi_graphs_similarity.ipynb
├── results/               # Directory to save experimental results
├── src/                   # Source code
│   ├── model/             # Core GraphQWalk model implementation
│   │   └── graphQwalk.py
│   ├── semb/              # Evaluation scripts (e.g., classification, clustering)
│   └── utils/             # Utility functions for experiment processing
└── README.md
```

## Requirements & Installation

This project uses Conda for environment management. The code was developed and tested on Ubuntu 20.04 and is written for Python 3.9.

1. **Create the Conda environment:** First, ensure you have Anaconda or Miniconda installed. Then, run the following command in your terminal from the project's root directory. This will create a new environment named `graphQwalk` with all the necessary dependencies.

   ```
   conda env create -f environment.yml
   ```

2. **Activate the environment:** Before running any scripts, activate the newly created environment:

   ```
   conda activate graphQwalk
   ```
   
## Important Setup

Before using the code, lines 2 and 3 of `src/utils/rw_dir.py` (`root_path` and `data_path`) need to be modified to your local file paths, and using **absolute paths** is necessary. 

For example:
```python
root_path = '/home/xxx/GraphQWalk'
data_path = '/home/xxx/GraphQWalk/data'
```

## Quick Start: Using GraphQWalk

Here is a basic example of how to generate node embeddings for a given graph `g` using the GraphQWalk model.

```python
import networkx as nx
from src.model.mygraph import Graph
from src.model.graphQwalk import GraphQWalk

# 1. Load your graph (using the custom Graph class from src/model/mygraph.py)
g = Graph(nx.karate_club_graph())
g.set_graph_tag("karate") # Neccesary: set a tag for the graph

# 2. Initialize the model
compute_model = GraphQWalk()

# 3. Set parameters
# Example parameters, please tune them for your specific task
E_seq_len = 128  # Embedding dimension
sigma = 2.0
time = 1.0
hop = 2

compute_model.set_parameters(graph=g, E_seq_len=E_seq_len, sigma=sigma, time=time, maxhop=hop)

# 4. Get the embeddings
device = 'cpu' # or 'cuda' if you have a GPU
n_jobs = 1 # Number of CPU cores to use (only applies when device='cpu')
embeddings = compute_model.get_embeddings(device=device, n_jobs=n_jobs)

print("Embeddings shape:", embeddings.shape)
```

## Reproducing Experiments

The `experiment/` folder contains the necessary code to reproduce the results from our paper.

- **Experiment 1: Analysis of Eigenspace Mixing and Perturbation Smoothing**
  - Run `experiment/1-eigenmixing.ipynb` to visualize the effect of the time parameter and the model's robustness.
- **Experiment 2: Intrinsic Evaluation Based on Sociological Equivalence**
  - Run `python experiment/2-intrinsic_evaluation.py` to evaluate how well GraphQWalk captures structural, automorphic, and regular equivalence.
- **Experiment 3: Mining Structural Equivalence within a Single Graph**
  - Run `experiment/3-single_graph_equivalence.ipynb` to reproduce the mirrored Karate club and synthetic graph experiments.
- **Experiment 4: Mining Structural Similarity within a Single Graph**
  - Run `experiment/4-single_graph_similarity.ipynb` for node classification and clustering tasks.
- **Experiment 5: Scalability of GraphQWalk and K-truncation**
  - Run `python 5-k_truncation.py` to reproduce the k truncation experiments.
- **Experiment 6: Mining Structural Similarity across Multiple Graphs**
  - Run `experiment/6-multi_graphs_similarity.ipynb` to reproduce the cross-graph alignment experiments.

## Citation

If you find this work useful for your research, please consider citing our paper:

```
@article{graphqwalk2025,
  title={GraphQWalk: Learning Structural Node Embeddings via Continuous Quantum Walk},
  author={Liu, Guojun and Zhao, Juanhong and Wei, Houzhou and Zhou, Zhengxiong and Song, Yunfei and Zhou, Xiaomei and Qi, Guangzhi},
  journal={IEEE Transactions on Network Science and Engineering},
  year={2025},
  volume={XX},
  number={XX},
  pages={XXXX-XXXX}
}
```

## License

This project is licensed under the MIT License. See the `LICENSE` file for details. 