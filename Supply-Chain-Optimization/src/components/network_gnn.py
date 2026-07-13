"""
Supply Chain GNN Pipeline
==========================
Constructs a supply-chain graph from the DataCo dataset, converts it to a
PyTorch Geometric (PyG) ``Data`` object, trains a lightweight Graph
Convolutional Network (GCN), and predicts *late-delivery disruption risk*
at the node level.

Graph Schema
------------
Nodes represent unique supply-chain entities at three hierarchical levels:

    Market  ──►  Order Region  ──►  Customer Segment

Node types (collapsed into a single homogeneous graph):
  - Level 0 : Market          (e.g., "Europe", "LATAM")
  - Level 1 : Order Region    (e.g., "Western Europe", "South America")
  - Level 2 : Customer Segment (e.g., "Consumer", "Corporate")

Edges represent supply-chain flows / containment:
  - Market      → Order Region    (a market contains regions)
  - Order Region → Customer Segment (a region serves customer segments)

Node Features (aggregated from transaction rows):
  - avg_late_risk          : mean late-delivery-risk flag (0/1)
  - avg_days_shipping_real : mean actual shipping days
  - avg_days_scheduled     : mean scheduled shipping days
  - avg_sales              : mean order sales
  - order_count            : total number of orders through this node
  - avg_benefit            : mean benefit per order

Node Label (for node classification):
  - Binary: 1 if avg_late_risk > 0.5 (node is "high disruption risk")
            0 otherwise

GCN Architecture
----------------
  GCNConv(in_feats → 32)  → ReLU → Dropout(0.3)
  GCNConv(32 → 16)        → ReLU → Dropout(0.3)
  Linear(16 → 2)           → log-softmax   [binary classification]

Total parameters: ~(in_feats × 32 + 32×16 + 16×2) ≈ < 2 000 params → trivially CPU-safe.

Hardware Constraints
--------------------
  - All tensors are float32 on CPU.
  - Graph is tiny (< 500 nodes in practice) — batched training is not needed.
  - PyG's ``SparseTensor`` is *not* used; plain edge-index COO format is used
    to avoid the ``torch-sparse`` optional dependency.
  - ``torch.set_num_threads(n_threads)`` caps CPU usage.

Outputs
-------
  artifacts/gnn_model.pth          — GCN state-dict
  artifacts/gnn_graph.pkl          — serialised NetworkX DiGraph
  artifacts/gnn_pyg_data.pkl       — serialised PyG Data object
  artifacts/gnn_metrics.json       — per-epoch loss/accuracy + final eval
  artifacts/gnn_node_predictions.npy — predicted labels for every node

Usage
-----
    from src.components.network_gnn import SupplyChainGNN, GNNConfig

    config = GNNConfig()
    gnn    = SupplyChainGNN(config)
    result = gnn.run()
    print(result.metrics)
"""

import gc
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from src.exception import SupplyChainException
from src.logger import logger
from src.utils import ensure_dir, load_json, read_csv_chunked, save_json, save_object

# ---------------------------------------------------------------------------
# Optional heavy imports — fail fast with clear install instructions
# ---------------------------------------------------------------------------

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

try:
    from torch_geometric.data import Data
    from torch_geometric.nn import GCNConv
    from torch_geometric.utils import from_networkx, add_self_loops, to_undirected
    _PYG_AVAILABLE = True
except ImportError:
    _PYG_AVAILABLE = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _artifacts_dir() -> str:
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "artifacts",
    )


def _require_libs() -> None:
    if not _TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch not installed.\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cpu"
        )
    if not _PYG_AVAILABLE:
        raise ImportError(
            "PyTorch Geometric not installed.\n"
            "  pip install torch-geometric\n"
            "For CPU-only without torch-sparse/torch-scatter:\n"
            "  pip install torch-geometric\n"
            "(torch-geometric >= 2.3 works without optional C++ extensions)"
        )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class GNNConfig:
    """
    All configurable knobs for the GNN pipeline.

    Attributes
    ----------
    data_path : str
        Path to the cleaned CSV (raw_cleaned.csv from DataIngestion).
        Falls back to train.csv if raw_cleaned is absent.
    model_path, graph_path, pyg_path, metrics_path, predictions_path : str
        Output artefact destinations.
    market_col, region_col, segment_col : str
        Cleaned column names used to build the supply-chain hierarchy graph.
    late_risk_col : str
        Column used to compute per-node average disruption risk (label source).
    feature_cols : list[str]
        Numeric columns aggregated per node to produce node feature vectors.
    risk_threshold : float
        Nodes with avg_late_risk > this value are labelled "1" (high risk).
    train_ratio, val_ratio : float
        Fractions of nodes used for train / validation masks (rest = test).
    hidden_dim : int
        GCN hidden-layer width (keep ≤ 64 for CPU).
    dropout : float
        Dropout probability between GCN layers.
    epochs : int
        Training epochs (keep ≤ 50 for CPU; 200 is fine for tiny graphs).
    learning_rate : float
    weight_decay : float
        L2 regularisation on model weights.
    n_threads : int
        ``torch.set_num_threads()`` value.  -1 = PyTorch default.
    random_state : int
    chunk_size : int
    """

    # --- data ---
    data_path: str = os.path.join(_artifacts_dir(), "raw_cleaned.csv")
    fallback_data_path: str = os.path.join(_artifacts_dir(), "train.csv")

    # --- output artefacts ---
    model_path:       str = os.path.join(_artifacts_dir(), "gnn_model.pth")
    graph_path:       str = os.path.join(_artifacts_dir(), "gnn_graph.pkl")
    pyg_path:         str = os.path.join(_artifacts_dir(), "gnn_pyg_data.pkl")
    metrics_path:     str = os.path.join(_artifacts_dir(), "gnn_metrics.json")
    predictions_path: str = os.path.join(_artifacts_dir(), "gnn_node_predictions.npy")

    # --- graph schema ---
    market_col:   str = "market"
    region_col:   str = "order_region"
    segment_col:  str = "customer_segment"
    late_risk_col: str = "late_delivery_risk"

    # Node feature columns (aggregated to node-level stats)
    feature_cols: List[str] = field(default_factory=lambda: [
        "late_delivery_risk",
        "days_for_shipping_real",
        "days_for_shipment_scheduled",
        "sales",
        "benefit_per_order",
        "order_item_quantity",
    ])

    # --- labelling ---
    risk_threshold: float = 0.5    # binary classification threshold

    # --- split masks ---
    train_ratio: float = 0.60
    val_ratio:   float = 0.20      # test = 1 - train - val

    # --- GCN architecture ---
    hidden_dim: int   = 32         # tiny hidden layer — CPU-safe
    dropout:    float = 0.30

    # --- training ---
    epochs:        int   = 200      # fast on tiny graph (< 500 nodes)
    learning_rate: float = 1e-2
    weight_decay:  float = 5e-4

    # --- hardware ---
    n_threads:    int = -1
    random_state: int = 42
    chunk_size:   int = 50_000


# ---------------------------------------------------------------------------
# GCN Model
# ---------------------------------------------------------------------------

class SupplyChainGCN(nn.Module):
    """
    Two-layer Graph Convolutional Network for node-level binary classification.

    Architecture
    ------------
    GCNConv(in → hidden)  → ReLU → Dropout
    GCNConv(hidden → 16)  → ReLU → Dropout
    Linear(16 → num_classes)

    Parameters
    ----------
    in_channels  : int  — number of node features.
    hidden_dim   : int  — hidden layer width.
    num_classes  : int  — output classes (2 for binary).
    dropout      : float
    """

    def __init__(
        self,
        in_channels:  int,
        hidden_dim:   int = 32,
        num_classes:  int = 2,
        dropout:      float = 0.3,
    ) -> None:
        super().__init__()
        self.conv1   = GCNConv(in_channels, hidden_dim)
        self.conv2   = GCNConv(hidden_dim, 16)
        self.head    = nn.Linear(16, num_classes)
        self.dropout = dropout

    def forward(
        self,
        x: "torch.Tensor",
        edge_index: "torch.Tensor",
    ) -> "torch.Tensor":
        """
        Parameters
        ----------
        x          : (N, F) node feature matrix.
        edge_index : (2, E) COO edge index.

        Returns
        -------
        torch.Tensor  — (N, num_classes) log-softmax scores.
        """
        # Layer 1
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 2
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Classification head
        x = self.head(x)
        return F.log_softmax(x, dim=-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Result Container
# ---------------------------------------------------------------------------

@dataclass
class GNNResult:
    """
    Immutable result bag returned by ``SupplyChainGNN.run()``.

    Attributes
    ----------
    metrics       : dict  — per-epoch loss/acc + final test metrics.
    predictions   : np.ndarray  — predicted class for every node.
    probabilities : np.ndarray  — softmax probability for class-1 (high risk).
    node_labels   : list[str]   — human-readable name for every node.
    model_path    : str
    graph_path    : str
    """

    metrics:       Dict[str, Any]
    predictions:   np.ndarray
    probabilities: np.ndarray
    node_labels:   List[str]
    model_path:    str
    graph_path:    str


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

class SupplyChainGNN:
    """
    Builds, trains, and evaluates a GCN on a synthetic supply-chain graph
    derived from the DataCo dataset.

    Parameters
    ----------
    config : GNNConfig

    Examples
    --------
    >>> gnn    = SupplyChainGNN(GNNConfig(epochs=50))
    >>> result = gnn.run()
    >>> print(result.metrics["test_accuracy"])
    """

    def __init__(self, config: GNNConfig) -> None:
        _require_libs()
        self.config = config
        self._set_seeds()
        if config.n_threads > 0:
            torch.set_num_threads(config.n_threads)
        self.device = torch.device("cpu")
        logger.info("SupplyChainGNN initialised | device=cpu")
        logger.debug("Config: %s", config)

    # ------------------------------------------------------------------
    # Seed
    # ------------------------------------------------------------------

    def _set_seeds(self) -> None:
        np.random.seed(self.config.random_state)
        if _TORCH_AVAILABLE:
            torch.manual_seed(self.config.random_state)

    # ------------------------------------------------------------------
    # 1. Data Loading
    # ------------------------------------------------------------------

    def _load_data(self) -> pd.DataFrame:
        """
        Load the cleaned transaction CSV.

        Prefers ``raw_cleaned.csv``; falls back to ``train.csv`` if absent.
        Tries UTF-8 first, then latin-1.

        Returns
        -------
        pd.DataFrame  — cleaned transaction-level DataFrame.
        """
        stage = "load_data"
        try:
            path = self.config.data_path
            if not Path(path).exists():
                path = self.config.fallback_data_path
                logger.warning(
                    "[%s] raw_cleaned.csv not found — falling back to train.csv: %s",
                    stage, path,
                )

            if not Path(path).exists():
                raise FileNotFoundError(
                    "Neither raw_cleaned.csv nor train.csv found in artifacts/.\n"
                    "Run DataIngestion first."
                )

            try:
                df = read_csv_chunked(path, chunk_size=self.config.chunk_size)
            except UnicodeDecodeError:
                logger.warning("[%s] UTF-8 failed — retrying with latin-1.", stage)
                df = pd.read_csv(path, encoding="latin-1", low_memory=True)

            logger.info(
                "[%s] Loaded | shape=%s | memory=%.2f MB",
                stage, df.shape, df.memory_usage(deep=True).sum() / 1024 ** 2,
            )
            return df
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # 2. Column Resolution
    # ------------------------------------------------------------------

    def _resolve_columns(self, df: pd.DataFrame) -> Tuple[str, str, str, str]:
        """
        Resolve graph-schema column names against what's actually in ``df``.

        Returns canonical (market_col, region_col, segment_col, risk_col).
        """
        stage = "resolve_columns"
        try:
            def _find(preferred: str, keywords: List[str]) -> str:
                if preferred in df.columns:
                    return preferred
                for kw in keywords:
                    matches = [c for c in df.columns if kw in c.lower()]
                    if matches:
                        logger.warning(
                            "[%s] '%s' not found — using '%s'.", stage, preferred, matches[0]
                        )
                        return matches[0]
                raise KeyError(
                    f"Cannot find column '{preferred}' (or similar) in DataFrame. "
                    f"Available: {df.columns.tolist()}"
                )

            market_col  = _find(self.config.market_col,   ["market"])
            region_col  = _find(self.config.region_col,   ["region", "order_region"])
            segment_col = _find(self.config.segment_col,  ["segment", "customer_segment"])
            risk_col    = _find(self.config.late_risk_col, ["late_delivery_risk", "late", "risk"])

            logger.info(
                "[%s] Resolved | market=%s | region=%s | segment=%s | risk=%s",
                stage, market_col, region_col, segment_col, risk_col,
            )
            return market_col, region_col, segment_col, risk_col
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # 3. Graph Construction with NetworkX
    # ------------------------------------------------------------------

    def _build_networkx_graph(
        self,
        df: pd.DataFrame,
        market_col:  str,
        region_col:  str,
        segment_col: str,
        risk_col:    str,
    ) -> Tuple[nx.DiGraph, Dict[str, int], Dict[int, str], Dict[str, Any]]:
        """
        Build a directed NetworkX graph representing the supply-chain hierarchy.

        Graph Topology
        --------------
        Market ──► Region ──► Customer Segment

        Each node carries a dictionary of features (aggregated from all
        transaction rows that pass through that entity):
          - avg_late_risk
          - avg_days_shipping_real
          - avg_days_scheduled
          - avg_sales
          - avg_benefit
          - avg_qty
          - order_count
          - node_level  (0=Market, 1=Region, 2=Segment)
          - label       (1 if avg_late_risk > threshold else 0)

        Parameters
        ----------
        df          : pd.DataFrame  — transaction-level data.
        market_col  : str
        region_col  : str
        segment_col : str
        risk_col    : str

        Returns
        -------
        (G, node_to_idx, idx_to_node, stats) : tuple
        """
        stage = "build_networkx_graph"
        try:
            G = nx.DiGraph()

            # --- Resolve feature columns to what's available ---
            def _safe_col(name: str) -> Optional[str]:
                return name if name in df.columns else None

            feat_map = {
                "days_real":  _safe_col("days_for_shipping_real"),
                "days_sched": _safe_col("days_for_shipment_scheduled"),
                "sales":      _safe_col("sales"),
                "benefit":    _safe_col("benefit_per_order"),
                "qty":        _safe_col("order_item_quantity"),
            }
            logger.info("[%s] Feature columns available: %s", stage, feat_map)

            # --- Helper: compute aggregated stats for a group ---
            def _agg_group(group_df: pd.DataFrame) -> Dict[str, float]:
                stats: Dict[str, float] = {
                    "avg_late_risk": float(pd.to_numeric(group_df[risk_col], errors="coerce").mean()),
                    "order_count":   float(len(group_df)),
                }
                for key, col in feat_map.items():
                    if col:
                        stats[f"avg_{key}"] = float(
                            pd.to_numeric(group_df[col], errors="coerce").mean()
                        )
                    else:
                        stats[f"avg_{key}"] = 0.0
                return stats

            # ----------------------------------------------------------
            # Build Market nodes (Level 0)
            # ----------------------------------------------------------
            logger.info("[%s] Building Market nodes...", stage)
            market_groups = df.groupby(market_col)
            for mkt, mdf in market_groups:
                node_id = f"MKT::{mkt}"
                stats   = _agg_group(mdf)
                label   = int(stats["avg_late_risk"] > self.config.risk_threshold)
                G.add_node(
                    node_id,
                    node_type  = "market",
                    node_level = 0,
                    label      = label,
                    **{k: (v if np.isfinite(v) else 0.0) for k, v in stats.items()},
                )

            # ----------------------------------------------------------
            # Build Order Region nodes (Level 1) + edges Market→Region
            # ----------------------------------------------------------
            logger.info("[%s] Building Region nodes + Market→Region edges...", stage)
            region_groups = df.groupby([market_col, region_col])
            for (mkt, region), rdf in region_groups:
                mkt_id    = f"MKT::{mkt}"
                region_id = f"RGN::{region}"
                stats     = _agg_group(rdf)
                label     = int(stats["avg_late_risk"] > self.config.risk_threshold)

                # Add region node (may already exist from another market — merge stats)
                if G.has_node(region_id):
                    # Node already added from a different market; update avg_late_risk
                    existing = G.nodes[region_id]["avg_late_risk"]
                    G.nodes[region_id]["avg_late_risk"] = (existing + stats["avg_late_risk"]) / 2
                    G.nodes[region_id]["order_count"] += stats["order_count"]
                else:
                    G.add_node(
                        region_id,
                        node_type  = "region",
                        node_level = 1,
                        label      = label,
                        **{k: (v if np.isfinite(v) else 0.0) for k, v in stats.items()},
                    )

                # Market → Region edge (directed supply flow)
                if not G.has_edge(mkt_id, region_id):
                    G.add_edge(mkt_id, region_id, edge_type="market_to_region")

            # ----------------------------------------------------------
            # Build Customer Segment nodes (Level 2) + edges Region→Segment
            # ----------------------------------------------------------
            logger.info("[%s] Building Segment nodes + Region→Segment edges...", stage)
            seg_groups = df.groupby([region_col, segment_col])
            for (region, segment), sdf in seg_groups:
                region_id = f"RGN::{region}"
                seg_id    = f"SEG::{segment}"
                stats     = _agg_group(sdf)
                label     = int(stats["avg_late_risk"] > self.config.risk_threshold)

                if G.has_node(seg_id):
                    G.nodes[seg_id]["avg_late_risk"] = (
                        G.nodes[seg_id]["avg_late_risk"] + stats["avg_late_risk"]
                    ) / 2
                    G.nodes[seg_id]["order_count"] += stats["order_count"]
                else:
                    G.add_node(
                        seg_id,
                        node_type  = "segment",
                        node_level = 2,
                        label      = label,
                        **{k: (v if np.isfinite(v) else 0.0) for k, v in stats.items()},
                    )

                if region_id in G and not G.has_edge(region_id, seg_id):
                    G.add_edge(region_id, seg_id, edge_type="region_to_segment")

            # ----------------------------------------------------------
            # Build node ID ↔ integer index mapping
            # ----------------------------------------------------------
            node_list   = list(G.nodes())
            node_to_idx = {n: i for i, n in enumerate(node_list)}
            idx_to_node = {i: n for n, i in node_to_idx.items()}

            graph_stats = {
                "n_nodes":    G.number_of_nodes(),
                "n_edges":    G.number_of_edges(),
                "n_markets":  sum(1 for _, d in G.nodes(data=True) if d.get("node_type") == "market"),
                "n_regions":  sum(1 for _, d in G.nodes(data=True) if d.get("node_type") == "region"),
                "n_segments": sum(1 for _, d in G.nodes(data=True) if d.get("node_type") == "segment"),
                "n_high_risk_nodes": sum(1 for _, d in G.nodes(data=True) if d.get("label") == 1),
            }

            logger.info(
                "[%s] NetworkX graph built | nodes=%d | edges=%d | "
                "markets=%d | regions=%d | segments=%d | high_risk_nodes=%d",
                stage,
                graph_stats["n_nodes"],   graph_stats["n_edges"],
                graph_stats["n_markets"], graph_stats["n_regions"],
                graph_stats["n_segments"], graph_stats["n_high_risk_nodes"],
            )
            return G, node_to_idx, idx_to_node, graph_stats

        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # 4. NetworkX → PyTorch Geometric Data
    # ------------------------------------------------------------------

    def _to_pyg_data(
        self,
        G:           nx.DiGraph,
        node_to_idx: Dict[str, int],
    ) -> "Data":
        """
        Convert the NetworkX graph to a PyG ``Data`` object.

        Node feature matrix (x) is built by stacking per-node attributes in a
        fixed order.  Missing attributes default to 0.0.

        Node labels (y) are integer class indices.

        Edges are converted to bidirectional (undirected message passing)
        with self-loops added for numerical stability.

        Returns
        -------
        torch_geometric.data.Data
        """
        stage = "to_pyg_data"
        try:
            # ---- Node feature matrix ----
            feature_keys = [
                "avg_late_risk",
                "avg_days_real",
                "avg_days_sched",
                "avg_sales",
                "avg_benefit",
                "avg_qty",
                "order_count",
                "node_level",
            ]
            n_nodes  = G.number_of_nodes()
            n_feats  = len(feature_keys)
            x_np     = np.zeros((n_nodes, n_feats), dtype=np.float32)
            y_np     = np.zeros(n_nodes,            dtype=np.int64)

            for node, data in G.nodes(data=True):
                idx = node_to_idx[node]
                for j, key in enumerate(feature_keys):
                    raw = data.get(key, 0.0)
                    x_np[idx, j] = float(raw) if np.isfinite(float(raw)) else 0.0
                y_np[idx] = int(data.get("label", 0))

            # Normalise continuous features column-wise (robust to outliers)
            for j in range(n_feats - 1):   # skip last col (node_level — categorical int)
                col = x_np[:, j]
                col_min, col_max = col.min(), col.max()
                if col_max - col_min > 1e-8:
                    x_np[:, j] = (col - col_min) / (col_max - col_min)

            # ---- Edge index (COO format) ----
            src_list, dst_list = [], []
            for u, v in G.edges():
                src_list.append(node_to_idx[u])
                dst_list.append(node_to_idx[v])

            edge_index_np = np.array([src_list, dst_list], dtype=np.int64)

            # Convert to tensors
            x          = torch.tensor(x_np,          dtype=torch.float32)
            y          = torch.tensor(y_np,           dtype=torch.long)
            edge_index = torch.tensor(edge_index_np,  dtype=torch.long)

            # Make bidirectional (undirected message-passing)
            edge_index = to_undirected(edge_index, num_nodes=n_nodes)

            # Add self-loops to every node (GCN stability)
            edge_index, _ = add_self_loops(edge_index, num_nodes=n_nodes)

            data = Data(x=x, edge_index=edge_index, y=y)
            data.num_nodes = n_nodes

            logger.info(
                "[%s] PyG Data | x=%s | edge_index=%s | y=%s | "
                "n_feats=%d | n_classes=%d",
                stage,
                tuple(data.x.shape),
                tuple(data.edge_index.shape),
                tuple(data.y.shape),
                n_feats,
                int(data.y.max().item()) + 1,
            )
            return data
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # 5. Train / Val / Test Masks
    # ------------------------------------------------------------------

    def _build_masks(self, n_nodes: int) -> Tuple[
        "torch.Tensor", "torch.Tensor", "torch.Tensor"
    ]:
        """
        Create random boolean masks for train / val / test splits.

        Returns
        -------
        (train_mask, val_mask, test_mask) : three 1-D bool tensors of shape (N,).
        """
        stage = "build_masks"
        try:
            rng   = np.random.RandomState(self.config.random_state)
            perm  = rng.permutation(n_nodes)

            n_train = max(1, int(n_nodes * self.config.train_ratio))
            n_val   = max(1, int(n_nodes * self.config.val_ratio))
            n_test  = n_nodes - n_train - n_val

            if n_test < 1:
                # If graph is tiny, ensure at least 1 test node
                n_train = max(1, n_nodes - 2)
                n_val   = 1
                n_test  = 1

            train_idx = perm[:n_train]
            val_idx   = perm[n_train : n_train + n_val]
            test_idx  = perm[n_train + n_val :]

            def _mask(indices: np.ndarray) -> "torch.Tensor":
                m = torch.zeros(n_nodes, dtype=torch.bool)
                m[torch.tensor(indices)] = True
                return m

            train_mask = _mask(train_idx)
            val_mask   = _mask(val_idx)
            test_mask  = _mask(test_idx)

            logger.info(
                "[%s] Masks | train=%d | val=%d | test=%d",
                stage, int(train_mask.sum()), int(val_mask.sum()), int(test_mask.sum()),
            )
            return train_mask, val_mask, test_mask
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # 6. Model Initialisation
    # ------------------------------------------------------------------

    def _build_model(self, in_channels: int, num_classes: int) -> SupplyChainGCN:
        """Instantiate the GCN and log its parameter count."""
        stage = "build_model"
        try:
            model = SupplyChainGCN(
                in_channels = in_channels,
                hidden_dim  = self.config.hidden_dim,
                num_classes = num_classes,
                dropout     = self.config.dropout,
            )
            n_params = model.count_parameters()
            logger.info(
                "[%s] SupplyChainGCN built | in=%d | hidden=%d | classes=%d | "
                "dropout=%.2f | params=%d",
                stage,
                in_channels, self.config.hidden_dim,
                num_classes, self.config.dropout, n_params,
            )
            return model.to(self.device)
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # 7. Training Loop
    # ------------------------------------------------------------------

    def _train(
        self,
        model:      SupplyChainGCN,
        data:       "Data",
        train_mask: "torch.Tensor",
        val_mask:   "torch.Tensor",
    ) -> Tuple[List[Dict], int]:
        """
        Full-graph (transductive) training loop.

        The entire graph is passed through the GCN on every epoch; gradients
        are computed only on training-mask nodes.  This is safe and fast for
        small graphs (< 1 000 nodes).

        Returns
        -------
        (epoch_history, best_epoch) : tuple
        """
        stage = "train"
        try:
            data  = data.to(self.device)
            x, edge_index, y = data.x, data.edge_index, data.y

            optimiser = torch.optim.Adam(
                model.parameters(),
                lr           = self.config.learning_rate,
                weight_decay = self.config.weight_decay,
            )
            criterion = nn.NLLLoss()

            history:     List[Dict] = []
            best_val_acc = -1.0
            best_epoch   = 0

            logger.info(
                "[%s] Training started | epochs=%d | lr=%.4f | wd=%.5f",
                stage, self.config.epochs, self.config.learning_rate,
                self.config.weight_decay,
            )

            total_t0 = time.perf_counter()

            for epoch in range(1, self.config.epochs + 1):
                # --- Train step ---
                model.train()
                optimiser.zero_grad(set_to_none=True)
                log_probs = model(x, edge_index)
                loss      = criterion(log_probs[train_mask], y[train_mask])
                loss.backward()
                optimiser.step()

                # --- Validation step ---
                model.eval()
                with torch.no_grad():
                    log_probs_eval = model(x, edge_index)
                    preds          = log_probs_eval.argmax(dim=-1)

                    def _acc(mask: "torch.Tensor") -> float:
                        correct = (preds[mask] == y[mask]).sum().item()
                        total   = int(mask.sum().item())
                        return correct / max(total, 1)

                    train_acc = _acc(train_mask)
                    val_acc   = _acc(val_mask)

                record = {
                    "epoch":     epoch,
                    "train_loss": round(float(loss.item()), 8),
                    "train_acc":  round(train_acc, 6),
                    "val_acc":    round(val_acc,   6),
                }
                history.append(record)

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_epoch   = epoch

                # Log every 10 epochs + first/last
                if epoch % 10 == 0 or epoch in (1, self.config.epochs):
                    logger.info(
                        "[%s] Epoch %3d/%d | loss=%.6f | train_acc=%.4f | val_acc=%.4f",
                        stage, epoch, self.config.epochs,
                        float(loss.item()), train_acc, val_acc,
                    )

            total_elapsed = time.perf_counter() - total_t0
            logger.info(
                "[%s] Training complete | total_time=%.2f s | "
                "best_val_acc=%.4f @ epoch %d",
                stage, total_elapsed, best_val_acc, best_epoch,
            )
            return history, best_epoch

        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # 8. Evaluation
    # ------------------------------------------------------------------

    def _evaluate(
        self,
        model:     SupplyChainGCN,
        data:      "Data",
        test_mask: "torch.Tensor",
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Run inference on the full graph and compute test-set metrics.

        Returns
        -------
        (predictions, probabilities, metrics) : tuple
          - predictions   : (N,) int array — predicted class per node.
          - probabilities : (N,) float array — P(class=1 | node).
          - metrics       : dict with accuracy, precision, recall, f1.
        """
        stage = "evaluate"
        try:
            model.eval()
            data = data.to(self.device)

            with torch.no_grad():
                log_probs = model(data.x, data.edge_index)
                probs     = log_probs.exp()          # (N, num_classes) — softmax
                preds     = probs.argmax(dim=-1)     # (N,) — predicted class

            preds_np  = preds.cpu().numpy()          # (N,)
            probs_np  = probs[:, 1].cpu().numpy()    # P(class=1) for each node
            y_np      = data.y.cpu().numpy()

            # Test-mask indices
            test_idx  = test_mask.numpy().astype(bool)
            y_test    = y_np[test_idx]
            p_test    = preds_np[test_idx]

            # Accuracy
            accuracy = float((p_test == y_test).mean())

            # Precision, Recall, F1 (binary)
            tp = int(((p_test == 1) & (y_test == 1)).sum())
            fp = int(((p_test == 1) & (y_test == 0)).sum())
            fn = int(((p_test == 0) & (y_test == 1)).sum())
            tn = int(((p_test == 0) & (y_test == 0)).sum())

            precision = tp / max(tp + fp, 1)
            recall    = tp / max(tp + fn, 1)
            f1        = 2 * precision * recall / max(precision + recall, 1e-8)

            # Class distribution in test set
            n_high_risk = int((y_test == 1).sum())
            n_low_risk  = int((y_test == 0).sum())

            metrics = {
                "test_accuracy":  round(accuracy,  6),
                "test_precision": round(precision, 6),
                "test_recall":    round(recall,    6),
                "test_f1":        round(f1,        6),
                "test_tp": tp, "test_fp": fp,
                "test_fn": fn, "test_tn": tn,
                "test_n_high_risk": n_high_risk,
                "test_n_low_risk":  n_low_risk,
                "n_test_nodes": int(test_idx.sum()),
            }

            logger.info(
                "[%s] Test | Acc=%.4f | P=%.4f | R=%.4f | F1=%.4f | "
                "TP=%d FP=%d FN=%d TN=%d",
                stage, accuracy, precision, recall, f1, tp, fp, fn, tn,
            )
            return preds_np, probs_np, metrics

        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # 9. Persistence
    # ------------------------------------------------------------------

    def _save_model(self, model: SupplyChainGCN) -> None:
        """Save GCN weights as a state-dict .pth file."""
        stage = "save_model"
        try:
            ensure_dir(os.path.dirname(self.config.model_path))
            torch.save(model.state_dict(), self.config.model_path)
            size_kb = os.path.getsize(self.config.model_path) / 1024
            logger.info(
                "[%s] GCN model saved | path=%s | size=%.1f KB",
                stage, self.config.model_path, size_kb,
            )
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    def _save_predictions(self, preds: np.ndarray, path: str) -> None:
        """Save per-node prediction array."""
        stage = "save_predictions"
        try:
            ensure_dir(os.path.dirname(path))
            np.save(path, preds)
            logger.info("[%s] Predictions saved | shape=%s | path=%s", stage, preds.shape, path)
        except Exception as e:
            raise SupplyChainException(e, sys, context=stage) from e

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> GNNResult:
        """
        Execute the full GNN pipeline end-to-end.

        Steps
        -----
        1.  Load cleaned transaction CSV.
        2.  Resolve column names.
        3.  Build NetworkX DiGraph (Market → Region → Segment).
        4.  Convert to PyG Data object (node features + COO edge index).
        5.  Build train / val / test boolean masks.
        6.  Instantiate SupplyChainGCN.
        7.  Train for ``config.epochs`` epochs (full-graph transductive).
        8.  Evaluate on test mask (accuracy, precision, recall, F1).
        9.  Persist: model .pth, NetworkX graph pkl, PyG Data pkl,
            predictions .npy, metrics .json.
        10. Return GNNResult.

        Returns
        -------
        GNNResult

        Raises
        ------
        SupplyChainException  — on any pipeline error.
        """
        try:
            logger.info("=" * 60)
            logger.info("SupplyChainGNN.run() — STARTED")
            logger.info("=" * 60)

            # 1. Load -------------------------------------------------------
            df = self._load_data()

            # 2. Resolve columns --------------------------------------------
            market_col, region_col, segment_col, risk_col = self._resolve_columns(df)

            # 3. Build NetworkX graph ----------------------------------------
            G, node_to_idx, idx_to_node, graph_stats = self._build_networkx_graph(
                df, market_col, region_col, segment_col, risk_col
            )
            del df   # release transaction DataFrame
            gc.collect()

            # 4. Convert to PyG Data ----------------------------------------
            pyg_data = self._to_pyg_data(G, node_to_idx)
            n_nodes   = pyg_data.num_nodes
            in_feats  = pyg_data.x.shape[1]
            num_classes = int(pyg_data.y.max().item()) + 1
            num_classes = max(num_classes, 2)   # ensure at least binary

            logger.info(
                "Graph | n_nodes=%d | in_feats=%d | num_classes=%d | "
                "n_edges(with self-loops)=%d",
                n_nodes, in_feats, num_classes, pyg_data.edge_index.shape[1],
            )

            # 5. Masks -------------------------------------------------------
            train_mask, val_mask, test_mask = self._build_masks(n_nodes)
            pyg_data.train_mask = train_mask
            pyg_data.val_mask   = val_mask
            pyg_data.test_mask  = test_mask

            # 6. Build model ------------------------------------------------
            model = self._build_model(in_feats, num_classes)

            # 7. Train -------------------------------------------------------
            epoch_history, best_epoch = self._train(model, pyg_data, train_mask, val_mask)

            # 8. Evaluate ---------------------------------------------------
            logger.info("=== Evaluating on test mask ===")
            preds_np, probs_np, eval_metrics = self._evaluate(model, pyg_data, test_mask)

            # 9. Persist ----------------------------------------------------
            logger.info("=== Saving artefacts ===")

            self._save_model(model)

            save_object(self.config.graph_path, G)
            logger.info("NetworkX graph saved → %s", self.config.graph_path)

            save_object(self.config.pyg_path, pyg_data)
            logger.info("PyG Data saved → %s", self.config.pyg_path)

            self._save_predictions(preds_np, self.config.predictions_path)

            full_metrics: Dict[str, Any] = {
                **eval_metrics,
                **graph_stats,
                "best_epoch":    best_epoch,
                "epoch_history": epoch_history[-10:],    # save last 10 epochs only
                "config": {
                    "hidden_dim":     self.config.hidden_dim,
                    "dropout":        self.config.dropout,
                    "epochs":         self.config.epochs,
                    "learning_rate":  self.config.learning_rate,
                    "weight_decay":   self.config.weight_decay,
                    "risk_threshold": self.config.risk_threshold,
                    "in_feats":       in_feats,
                    "num_classes":    num_classes,
                    "n_nodes":        n_nodes,
                    "n_edges":        int(pyg_data.edge_index.shape[1]),
                    "market_col":     market_col,
                    "region_col":     region_col,
                    "segment_col":    segment_col,
                    "risk_col":       risk_col,
                },
            }
            save_json(self.config.metrics_path, full_metrics)

            # 10. Build result ----------------------------------------------
            node_labels = [idx_to_node[i] for i in range(n_nodes)]

            result = GNNResult(
                metrics       = full_metrics,
                predictions   = preds_np,
                probabilities = probs_np,
                node_labels   = node_labels,
                model_path    = self.config.model_path,
                graph_path    = self.config.graph_path,
            )

            logger.info("=" * 60)
            logger.info("SupplyChainGNN.run() — COMPLETED SUCCESSFULLY")
            logger.info("  Nodes    : %d  |  Edges: %d", n_nodes, graph_stats["n_edges"])
            logger.info("  Test Acc : %.4f  |  F1: %.4f",
                        eval_metrics["test_accuracy"], eval_metrics["test_f1"])
            logger.info("  Model    : %s", self.config.model_path)
            logger.info("=" * 60)

            # 11. MLflow logging -------------------------------------------
            try:
                from src.pipeline.mlflow_utils import MLflowLogger
                mlf_params = {
                    "hidden_dim":     self.config.hidden_dim,
                    "dropout":        self.config.dropout,
                    "epochs":         self.config.epochs,
                    "learning_rate":  self.config.learning_rate,
                    "weight_decay":   self.config.weight_decay,
                    "risk_threshold": self.config.risk_threshold,
                    "train_ratio":    self.config.train_ratio,
                    "val_ratio":      self.config.val_ratio,
                    "random_state":   self.config.random_state,
                    "n_nodes":        n_nodes,
                    "n_edges":        graph_stats["n_edges"],
                    "in_feats":       in_feats,
                    "num_classes":    num_classes,
                }
                mlf_metrics = {
                    "test_accuracy":  eval_metrics.get("test_accuracy",  0.0),
                    "test_f1":        eval_metrics.get("test_f1",        0.0),
                    "test_precision": eval_metrics.get("test_precision", 0.0),
                    "test_recall":    eval_metrics.get("test_recall",    0.0),
                    "best_epoch":     float(best_epoch),
                    "n_high_risk":    float(graph_stats.get("n_high_risk_nodes", 0)),
                }
                with MLflowLogger(
                    "gnn_risk",
                    run_name = "SupplyChainGCN",
                    params   = mlf_params,
                ) as mlf:
                    mlf.log_metrics(mlf_metrics)
                    mlf.log_epoch_metrics(
                        epoch_history,
                        ["train_loss", "train_acc", "val_acc"],
                    )
                    mlf.log_artifact(self.config.model_path)
                    mlf.log_artifact(self.config.metrics_path)
            except Exception as _mlf_err:
                logger.warning("MLflow logging skipped: %s", _mlf_err)

            return result

        except SupplyChainException:
            raise
        except Exception as e:
            raise SupplyChainException(e, sys, context="SupplyChainGNN.run") from e


# ---------------------------------------------------------------------------
# Script entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logger.info("Running SupplyChainGNN as standalone script.")
    try:
        config = GNNConfig(epochs=100)
        gnn    = SupplyChainGNN(config)
        result = gnn.run()
        print(
            f"\nGNN Pipeline Complete\n"
            f"  Nodes      : {result.metrics['n_nodes']}\n"
            f"  Edges      : {result.metrics['n_edges']}\n"
            f"  Test Acc   : {result.metrics['test_accuracy']:.4f}\n"
            f"  Test F1    : {result.metrics['test_f1']:.4f}\n"
            f"  Model path : {result.model_path}"
        )
        print("\nNode risk predictions:")
        for label, pred, prob in zip(
            result.node_labels[:10],
            result.predictions[:10],
            result.probabilities[:10],
        ):
            risk = "HIGH" if pred == 1 else "LOW"
            print(f"  {label:35s}  risk={risk}  p(high)={prob:.3f}")
    except SupplyChainException as exc:
        logger.error("SupplyChainGNN failed: %s", exc)
        sys.exit(1)
