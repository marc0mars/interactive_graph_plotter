# Copyright Marco Schmid, LMU Munich

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.widgets import TextBox, Button

# Optional SciPy for sparse eigensolvers
try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

# LaTeX-like fonts without requiring a LaTeX installation
mpl.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "mathtext.fontset": "cm",  # Computer Modern math
})


class GraphEigenGUI:
    def __init__(self):
        # Graph + layout
        self.G = nx.Graph()
        self.pos = {}          # node -> (x, y) for main layout
        self.next_node_id = 0
        self.selected_node = None  # vertex selection / ball center

        # Eigenstuff
        self.matrix_type = "A"  # "A" = adjacency, "L" = Laplacian
        self.node_list = []
        self.eigvals = None
        self.eigvecs = None
        self.ipr = None
        self.selected_eig_index = None

        # Eigen computation method
        self.eig_method = "dense"   # "dense" or "sparse"
        self.sparse_k = 50          # number of eigenpairs in sparse mode

        # ER graph parameters
        self.er_n = 30
        self.er_p = 0.1

        # Ball / induced subgraph view
        self.ball_radius = 1
        self.ball_nodes = None  # None = no ball shown
        self.ball_xlim = (0, 1)
        self.ball_ylim = (0, 1)

        # Colormap & colorbar
        self.cmap = plt.get_cmap("RdBu_r")
        self.color_norm = None
        self.cbar = None

        # View limits for main graph (scroll zoom)
        self.graph_xlim = (0, 1)
        self.graph_ylim = (0, 1)

        # Spectrum display mode: "lambda" or "ipr"
        self.spectrum_mode = "lambda"

        # Toggles
        self.show_edges = True                # toggle with 'x'
        self.only_giant_component = False     # toggle with 'g'

        # ---- Figure + layout ----
        self.fig = plt.figure(figsize=(9, 8))
        gs = self.fig.add_gridspec(
            2, 2,
            width_ratios=[6, 2],
            height_ratios=[2, 1],
        )
        self.ax_graph = self.fig.add_subplot(gs[0, 0])  # main graph
        self.ax_spec = self.fig.add_subplot(gs[1, 0])   # spectrum (λ or IPR)
        self.ax_cbar = self.fig.add_subplot(gs[0, 1])   # colorbar
        self.ax_ball = self.fig.add_subplot(gs[1, 1])   # ball layout panel

        # Reserve space at bottom for buttons / textboxes
        self.fig.subplots_adjust(
            left=0.06,
            right=0.98,
            bottom=0.16,  # everything below this is free for controls
            top=0.94,
            wspace=0.3,
            hspace=0.25,
        )

        # Colorbar axis: make it thinner inside its cell
        pos_cbar = self.ax_cbar.get_position()
        self.ax_cbar.set_position([
            pos_cbar.x0 + 0.4 * pos_cbar.width,   # shift right
            pos_cbar.y0,
            0.2 * pos_cbar.width,                # much thinner
            pos_cbar.height,
        ])
        self.ax_cbar.set_visible(False)

        # --- Controls at bottom ---
        # First row (bottom): n, p, r, Generate, Clear
        ax_n_box = self.fig.add_axes([0.05, 0.02, 0.09, 0.045])
        ax_p_box = self.fig.add_axes([0.17, 0.02, 0.09, 0.045])
        ax_r_box = self.fig.add_axes([0.29, 0.02, 0.07, 0.045])
        ax_btn   = self.fig.add_axes([0.39, 0.02, 0.20, 0.055])
        ax_clear = self.fig.add_axes([0.62, 0.02, 0.18, 0.055])

        # Second row (just above): Star, Complete, Ring
        ax_star = self.fig.add_axes([0.05, 0.08, 0.15, 0.045])
        ax_comp = self.fig.add_axes([0.25, 0.08, 0.15, 0.045])
        ax_ring = self.fig.add_axes([0.45, 0.08, 0.15, 0.045])

        # Make control axes plain (no ticks, no frames)
        for ax_ctrl in (
            ax_n_box, ax_p_box, ax_r_box,
            ax_btn, ax_clear,
            ax_star, ax_comp, ax_ring
        ):
            ax_ctrl.set_xscale("linear")
            ax_ctrl.set_yscale("linear")
            ax_ctrl.set_xticks([])
            ax_ctrl.set_yticks([])
            ax_ctrl.set_frame_on(False)
            for spine in ax_ctrl.spines.values():
                spine.set_visible(False)

        # Text boxes / buttons
        self.textbox_n = TextBox(ax_n_box, "n =", initial=str(self.er_n))
        self.textbox_p = TextBox(ax_p_box, "p =", initial=f"{self.er_p:.3f}")
        self.textbox_r = TextBox(ax_r_box, "r =", initial=str(self.ball_radius))
        self.button_generate = Button(ax_btn, "Generate G(n,p)")
        self.button_clear = Button(ax_clear, "Clear graph")

        self.button_star = Button(ax_star, "Star")
        self.button_complete = Button(ax_comp, "Complete")
        self.button_ring = Button(ax_ring, "Ring")

        self.textbox_n.on_submit(self.on_n_submit)
        self.textbox_p.on_submit(self.on_p_submit)
        self.textbox_r.on_submit(self.on_r_submit)
        self.button_generate.on_clicked(self.on_button_generate)
        self.button_clear.on_clicked(self.on_button_clear)

        self.button_star.on_clicked(self.on_button_star)
        self.button_complete.on_clicked(self.on_button_complete)
        self.button_ring.on_clicked(self.on_button_ring)

        # Events
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)

        self.setup_axes()
        self.redraw_all()

    # ---------- helpers ----------

    @staticmethod
    def normalize_positions(pos_dict):
        """Rescale positions to [0,1]x[0,1] so the whole graph fits."""
        if not pos_dict:
            return {}
        xs = [p[0] for p in pos_dict.values()]
        ys = [p[1] for p in pos_dict.values()]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        dx = max_x - min_x
        dy = max_y - min_y
        if dx == 0:
            dx = 1.0
        if dy == 0:
            dy = 1.0
        return {
            node: ((x - min_x) / dx, (y - min_y) / dy)
            for node, (x, y) in pos_dict.items()
        }

    def toolbar_mode(self):
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if toolbar is None:
            return ""
        return getattr(toolbar, "mode", "") or ""

    # ---------- setup & drawing ----------

    def setup_axes(self):
        self.ax_graph.set_xlim(*self.graph_xlim)
        self.ax_graph.set_ylim(*self.graph_ylim)
        self.ax_graph.set_xticks([])
        self.ax_graph.set_yticks([])

        self.ax_spec.set_xlabel(r"eigenvalue index $k$")
        self.ax_spec.set_ylabel(r"$\lambda_k$")

    def draw_graph(self):
        self.ax_graph.clear()
        self.ax_graph.set_xticks([])
        self.ax_graph.set_yticks([])
        self.ax_graph.set_frame_on(False)
        for spine in self.ax_graph.spines.values():
            spine.set_visible(False)

        mt = "Adjacency" if self.matrix_type == "A" else "Laplacian"
        eig_info = ""
        if self.eigvals is not None:
            eig_info = f" | {len(self.eigvals)} eigenpairs ({self.eig_method})"
        er_info = f"G(n,p): n={self.er_n}, p={self.er_p:.3f}"
        ball_info = f"r={self.ball_radius} (press 'b' to toggle ball)"
        edge_info = "edges:on (press `x`)" if self.show_edges else "edges:off (press `x`)"
        giant_info = "giant:on (press `g`)" if self.only_giant_component else "giant:off (press `g`)"
        method_info = f"eig method: {self.eig_method}"
        line1 = (
            "Left-click empty: add node | Left-click node→node: toggle edge | "
            "Right-click node: delete node"
        )
        line2 = (
            "Scroll / toolbar: zoom & pan | "
            f"{er_info}, {ball_info} | {edge_info}, {giant_info} | "
            f"{method_info} (press 's'), Matrix: {mt} (press 'a' or 'l'){eig_info}"
        )
        self.ax_graph.set_title(line1 + "\n" + line2, fontsize=9)

        nodes = list(self.G.nodes())
        node_set = set(nodes)
        edges = [(u, v) for u, v in self.G.edges() if u in node_set and v in node_set]

        # Edges in main graph
        if self.show_edges:
            for u, v in edges:
                x1, y1 = self.pos[u]
                x2, y2 = self.pos[v]
                self.ax_graph.plot(
                    [x1, x2],
                    [y1, y2],
                    linewidth=1,
                    color="0.7",
                    zorder=1,
                )

        if nodes:
            xs = [self.pos[n][0] for n in nodes]
            ys = [self.pos[n][1] for n in nodes]

            colors = []
            eigen_active = (
                self.eigvals is not None
                and self.eigvecs is not None
                and self.selected_eig_index is not None
            )
            if not eigen_active:
                self.color_norm = None
                for n in nodes:
                    if n == self.selected_node:
                        colors.append("#d62728")
                    else:
                        colors.append("#1f77b4")
            else:
                v = self.eigvecs[:, self.selected_eig_index]
                vmax = np.max(np.abs(v)) if v.size > 0 else 1.0
                if vmax == 0:
                    vmax = 1.0
                self.color_norm = Normalize(vmin=-vmax, vmax=vmax)
                val_map = {node: val for node, val in zip(self.node_list, v)}
                for n in nodes:
                    val = val_map.get(n, 0.0)
                    colors.append(self.cmap(self.color_norm(val)))

            self.ax_graph.scatter(xs, ys, s=40, c=colors, zorder=2)

            # Highlight selected vertex
            if self.selected_node is not None and self.selected_node in self.pos:
                sx, sy = self.pos[self.selected_node]
                self.ax_graph.scatter(
                    [sx], [sy],
                    s=80,
                    facecolors="none",
                    edgecolors="black",
                    linewidths=1.5,
                    zorder=3,
                )

        self.ax_graph.set_xlim(*self.graph_xlim)
        self.ax_graph.set_ylim(*self.graph_ylim)

        # Colorbar
        if self.color_norm is not None:
            sm = ScalarMappable(norm=self.color_norm, cmap=self.cmap)
            sm.set_array([])
            self.ax_cbar.clear()
            self.ax_cbar.set_visible(True)
            self.cbar = self.fig.colorbar(sm, cax=self.ax_cbar)
            self.cbar.set_label(r"$v_k(i)$")
            self.cbar.ax.tick_params(labelsize=8)
        else:
            self.ax_cbar.clear()
            self.ax_cbar.set_visible(False)
            self.cbar = None

    def draw_ball(self):
        self.ax_ball.clear()
        self.ax_ball.set_xticks([])
        self.ax_ball.set_yticks([])
        self.ax_ball.set_frame_on(False)
        for spine in self.ax_ball.spines.values():
            spine.set_visible(False)

        if self.ball_nodes is None or len(self.ball_nodes) == 0:
            self.ax_ball.set_title("ball view (press `b`)", fontsize=9)
            return

        nodes = [n for n in self.G.nodes() if n in self.ball_nodes]
        if not nodes:
            self.ax_ball.set_title("ball view (empty)", fontsize=9)
            return

        G_ball = self.G.subgraph(nodes).copy()
        pos_ball = nx.spring_layout(G_ball)
        pos_ball = self.normalize_positions(pos_ball)

        edges = list(G_ball.edges())

        if self.show_edges:
            for u, v in edges:
                x1, y1 = pos_ball[u]
                x2, y2 = pos_ball[v]
                self.ax_ball.plot(
                    [x1, x2],
                    [y1, y2],
                    linewidth=1,
                    color="0.7",
                    zorder=1,
                )

        xs = [pos_ball[n][0] for n in nodes]
        ys = [pos_ball[n][1] for n in nodes]

        colors = []
        eigen_active = (
            self.eigvals is not None
            and self.eigvecs is not None
            and self.selected_eig_index is not None
        )
        if not eigen_active:
            for n in nodes:
                if n == self.selected_node:
                    colors.append("#d62728")
                else:
                    colors.append("#1f77b4")
        else:
            v = self.eigvecs[:, self.selected_eig_index]
            vmax = np.max(np.abs(v)) if v.size > 0 else 1.0
            if vmax == 0:
                vmax = 1.0
            if self.color_norm is None:
                self.color_norm = Normalize(vmin=-vmax, vmax=vmax)
            val_map = {node: val for node, val in zip(self.node_list, v)}
            for n in nodes:
                val = val_map.get(n, 0.0)
                colors.append(self.cmap(self.color_norm(val)))

        self.ax_ball.scatter(xs, ys, s=40, c=colors, zorder=2)

        if self.selected_node is not None and self.selected_node in pos_ball:
            sx, sy = pos_ball[self.selected_node]
            self.ax_ball.scatter(
                [sx], [sy],
                s=80,
                facecolors="none",
                edgecolors="black",
                linewidths=1.5,
                zorder=3,
            )

        self.ax_ball.set_xlim(*self.ball_xlim)
        self.ax_ball.set_ylim(*self.ball_ylim)
        self.ax_ball.set_title("ball layout", fontsize=9)

    def draw_spectrum(self):
        self.ax_spec.clear()
        self.ax_spec.set_frame_on(False)
        for spine in self.ax_spec.spines.values():
            spine.set_visible(False)

        mode_str = "λ_k" if self.spectrum_mode == "lambda" else "IPR"
        self.ax_spec.set_xlabel(
            rf"eigenvalue index $k$ (mode: {mode_str}, press `i` to toggle)"
        )

        if self.spectrum_mode == "lambda":
            label = r"$\lambda_k(A)$" if self.matrix_type == "A" else r"$\lambda_k(L)$"
        else:
            label = r"$\mathrm{IPR}(v_k)$"
        self.ax_spec.set_ylabel(label)

        if self.eigvals is None:
            self.ax_spec.text(
                0.5,
                0.5,
                r"Press `e` to compute eigenvalues",
                ha="center",
                va="center",
                transform=self.ax_spec.transAxes,
            )
            return

        x = np.arange(len(self.eigvals))
        if self.spectrum_mode == "lambda":
            y = self.eigvals
        else:
            if self.ipr is None:
                self.ipr = np.sum(np.abs(self.eigvecs) ** 4, axis=0)
            y = self.ipr

        self.ax_spec.scatter(x, y, s=30)

        if self.selected_eig_index is not None:
            self.ax_spec.scatter(
                [self.selected_eig_index],
                [y[self.selected_eig_index]],
                s=90,
                facecolors="none",
                edgecolors="#d62728",
                linewidths=2,
            )

            # value of v_k at selected node
            node_info = ""
            if (
                self.selected_node is not None
                and self.node_list
                and self.eigvecs is not None
            ):
                try:
                    idx = self.node_list.index(self.selected_node)
                    val = self.eigvecs[idx, self.selected_eig_index]
                    node_info = f", node {self.selected_node}, v_k(i) = {val:.6f}"
                except ValueError:
                    node_info = ""

            if self.spectrum_mode == "ipr":
                lam = self.eigvals[self.selected_eig_index]
                ipr_val = y[self.selected_eig_index]
                title_str = (
                    rf"Selected: $k={self.selected_eig_index}$, "
                    rf"$\lambda_k = {lam:.4f}$, "
                    rf"$\mathrm{{IPR}}(v_k) = {ipr_val:.4f}$"
                )
                if node_info:
                    title_str += node_info
                self.ax_spec.set_title(title_str, fontsize=9)
            else:
                lam = self.eigvals[self.selected_eig_index]
                title_str = (
                    rf"Selected: $k={self.selected_eig_index}$, "
                    rf"$\lambda_k = {lam:.4f}$"
                )
                if node_info:
                    title_str += node_info
                self.ax_spec.set_title(title_str, fontsize=9)
        else:
            if self.spectrum_mode == "lambda":
                self.ax_spec.set_title(r"$\lambda_k$ vs index $k$", fontsize=9)
            else:
                self.ax_spec.set_title(r"$\mathrm{IPR}(v_k)$ vs index $k$", fontsize=9)

        self.ax_spec.set_xlim(-0.5, len(self.eigvals) - 0.5)
        self.ax_spec.set_xticks(x)
        self.ax_spec.set_xticklabels([])

    def redraw_all(self):
        self.draw_graph()
        self.draw_spectrum()
        self.draw_ball()
        self.fig.canvas.draw_idle()

    # ---------- eigen computation ----------

    def recompute_eigendecomposition(self):
        n = self.G.number_of_nodes()
        if n == 0:
            self.eigvals = None
            self.eigvecs = None
            self.ipr = None
            self.selected_eig_index = None
            self.color_norm = None
            self.redraw_all()
            return

        try:
            self.node_list = sorted(self.G.nodes())
        except TypeError:
            self.node_list = list(self.G.nodes())

        use_sparse = (
            self.eig_method == "sparse"
            and HAVE_SCIPY
            and n > 2
        )

        if use_sparse:
            if self.matrix_type == "A":
                M = nx.to_scipy_sparse_array(
                    self.G, nodelist=self.node_list, format="csr", dtype=float
                )
            else:
                M = nx.laplacian_matrix(
                    self.G, nodelist=self.node_list
                ).astype(float).tocsr()

            k = min(self.sparse_k, n - 1)
            if k < 1:
                use_sparse = False
            else:
                which = "LM" if self.matrix_type == "A" else "SM"
                vals, vecs = spla.eigsh(M, k=k, which=which)
                order = np.argsort(vals)
                vals = vals[order]
                vecs = vecs[:, order]
                self.eigvals = vals
                self.eigvecs = vecs

        if not use_sparse:
            if self.matrix_type == "A":
                M = nx.to_numpy_array(self.G, nodelist=self.node_list)
            else:
                M = nx.laplacian_matrix(
                    self.G, nodelist=self.node_list
                ).astype(float).todense()
                M = np.asarray(M)
            vals, vecs = np.linalg.eigh(M)
            self.eigvals = vals
            self.eigvecs = vecs

        self.ipr = np.sum(np.abs(self.eigvecs) ** 4, axis=0)
        self.selected_eig_index = None
        self.color_norm = None

        self.redraw_all()

    # ---------- graph generation ----------

    def generate_er_graph(self):
        """Generate a new G(n,p), optionally restricted to the giant component."""
        n = max(1, int(self.er_n))
        p = min(1.0, max(0.0, float(self.er_p)))
        self.er_n, self.er_p = n, p
        G_full = nx.erdos_renyi_graph(n, p)
        if self.only_giant_component and G_full.number_of_nodes() > 0:
            components = list(nx.connected_components(G_full))
            if components:
                giant = max(components, key=len)
                G = G_full.subgraph(giant).copy()
            else:
                G = G_full
        else:
            G = G_full
        pos = nx.spring_layout(G)
        pos = self.normalize_positions(pos)
        self.set_graph(G, pos=pos)

    def generate_star_graph(self):
        """Generate a star graph on n nodes (K_{1,n-1})."""
        n = max(2, int(self.er_n))
        m = n - 1
        G = nx.star_graph(m)  # m+1 nodes total = n
        pos = nx.spring_layout(G)
        pos = self.normalize_positions(pos)
        self.set_graph(G, pos=pos)

    def generate_complete_graph(self):
        """Generate a complete graph K_n on n nodes."""
        n = max(1, int(self.er_n))
        G = nx.complete_graph(n)
        pos = nx.spring_layout(G)
        pos = self.normalize_positions(pos)
        self.set_graph(G, pos=pos)

    def generate_ring_graph(self):
        """Generate a ring / cycle graph C_n on n nodes."""
        n = max(3, int(self.er_n))
        G = nx.cycle_graph(n)
        pos = nx.spring_layout(G)
        pos = self.normalize_positions(pos)
        self.set_graph(G, pos=pos)

    # ---------- interaction helpers ----------

    def get_node_at(self, x, y, threshold=0.03):
        if x is None or y is None:
            return None
        closest = None
        closest_dist2 = threshold**2
        for n, (xn, yn) in self.pos.items():
            d2 = (x - xn) ** 2 + (y - yn) ** 2
            if d2 <= closest_dist2:
                closest = n
                closest_dist2 = d2
        return closest

    def invalidate_eigs(self):
        self.eigvals = None
        self.eigvecs = None
        self.ipr = None
        self.selected_eig_index = None
        self.color_norm = None

    def update_ball_nodes_if_active(self):
        if self.ball_nodes is None:
            return
        if self.selected_node is None or self.selected_node not in self.G:
            self.ball_nodes = None
            return
        lengths = nx.single_source_shortest_path_length(
            self.G, self.selected_node, cutoff=self.ball_radius
        )
        self.ball_nodes = set(lengths.keys())

    def _set_selected_eigen_index(self, k):
        if self.eigvals is None or self.eigvecs is None:
            return
        if k < 0 or k >= len(self.eigvals):
            return
        self.selected_eig_index = int(k)
        v = self.eigvecs[:, self.selected_eig_index]
        idx = int(np.argmax(np.abs(v)))
        if 0 <= idx < len(self.node_list):
            self.selected_node = self.node_list[idx]
        self.update_ball_nodes_if_active()

    # ---------- mouse & keyboard ----------

    def on_click(self, event):
        if self.toolbar_mode() != "":
            return
        if event.inaxes is None:
            return

        if event.inaxes == self.ax_graph:
            self.handle_graph_click(event)
        elif event.inaxes == self.ax_spec:
            self.handle_spectrum_click(event)

        self.redraw_all()

    def handle_graph_click(self, event):
        x, y = event.xdata, event.ydata
        node = self.get_node_at(x, y)
        graph_changed = False

        eigen_active = (
            self.eigvals is not None
            and self.eigvecs is not None
            and self.selected_eig_index is not None
        )

        if event.button == 1:
            if eigen_active:
                if node is not None:
                    if self.selected_node == node:
                        self.selected_node = None
                    else:
                        self.selected_node = node
                    self.update_ball_nodes_if_active()
                graph_changed = False
            else:
                if node is None:
                    n = self.next_node_id
                    self.next_node_id += 1
                    self.G.add_node(n)
                    self.pos[n] = (x, y)
                    self.selected_node = None
                    graph_changed = True
                else:
                    if self.selected_node is None:
                        self.selected_node = node
                    else:
                        if node == self.selected_node:
                            self.selected_node = None
                        else:
                            u, v = self.selected_node, node
                            if self.G.has_edge(u, v):
                                self.G.remove_edge(u, v)
                            else:
                                self.G.add_edge(u, v)
                            self.selected_node = None
                            graph_changed = True

        elif event.button == 3:
            if eigen_active:
                graph_changed = False
            else:
                if node is not None:
                    self.G.remove_node(node)
                    self.pos.pop(node, None)
                    if self.selected_node == node:
                        self.selected_node = None
                    graph_changed = True

        if graph_changed:
            self.invalidate_eigs()
            self.ball_nodes = None

    def handle_spectrum_click(self, event):
        if self.eigvals is None or self.eigvecs is None:
            return
        if event.xdata is None or event.ydata is None:
            return

        x_click, y_click = event.xdata, event.ydata
        x_points = np.arange(len(self.eigvals))
        if self.spectrum_mode == "lambda":
            y_points = self.eigvals
        else:
            if self.ipr is None:
                self.ipr = np.sum(np.abs(self.eigvecs) ** 4, axis=0)
            y_points = self.ipr

        dists2 = (x_points - x_click) ** 2 + (y_points - y_click) ** 2
        k = int(np.argmin(dists2))
        if np.sqrt(dists2[k]) < 0.5:
            self._set_selected_eigen_index(k)
        else:
            self.selected_eig_index = None

    def on_key_press(self, event):
        key = event.key
        if key == "e":
            self.recompute_eigendecomposition()
        elif key == "a":
            self.matrix_type = "A"
            if self.G.number_of_nodes() > 0 and self.eigvals is not None:
                self.recompute_eigendecomposition()
            else:
                self.redraw_all()
        elif key == "l":
            self.matrix_type = "L"
            if self.G.number_of_nodes() > 0 and self.eigvals is not None:
                self.recompute_eigendecomposition()
            else:
                self.redraw_all()
        elif key == "r":
            self.generate_er_graph()
        elif key == "b":
            self.toggle_ball_view()
        elif key == "c":
            self.clear_graph()
        elif key == "i":
            self.spectrum_mode = "ipr" if self.spectrum_mode == "lambda" else "lambda"
            self.redraw_all()
        elif key == "x":
            self.show_edges = not self.show_edges
            self.redraw_all()
        elif key == "g":
            self.only_giant_component = not self.only_giant_component
            self.redraw_all()
        elif key == "s":
            if self.eig_method == "dense":
                if HAVE_SCIPY:
                    self.eig_method = "sparse"
                else:
                    self.eig_method = "dense"
            else:
                self.eig_method = "dense"
            if self.G.number_of_nodes() > 0 and self.eigvals is not None:
                self.recompute_eigendecomposition()
            else:
                self.redraw_all()
        elif key == "right":
            if self.eigvals is not None and len(self.eigvals) > 0:
                if self.selected_eig_index is None:
                    k = 0
                else:
                    k = min(self.selected_eig_index + 1, len(self.eigvals) - 1)
                self._set_selected_eigen_index(k)
                self.redraw_all()
        elif key == "left":
            if self.eigvals is not None and len(self.eigvals) > 0:
                if self.selected_eig_index is None:
                    k = len(self.eigvals) - 1
                else:
                    k = max(self.selected_eig_index - 1, 0)
                self._set_selected_eigen_index(k)
                self.redraw_all()

    def toggle_ball_view(self):
        if self.ball_nodes is None:
            if self.selected_node is None or self.selected_node not in self.G:
                return
            lengths = nx.single_source_shortest_path_length(
                self.G, self.selected_node, cutoff=self.ball_radius
            )
            self.ball_nodes = set(lengths.keys())
            self.ball_xlim = (0, 1)
            self.ball_ylim = (0, 1)
        else:
            self.ball_nodes = None
            self.ball_xlim = (0, 1)
            self.ball_ylim = (0, 1)
        self.redraw_all()

    def on_scroll(self, event):
        if event.inaxes not in (self.ax_graph, self.ax_ball):
            return

        base_scale = 1.2
        if event.button == "up":
            scale_factor = 1 / base_scale
        elif event.button == "down":
            scale_factor = base_scale
        else:
            return

        ax = event.inaxes
        cur_xlim = ax.get_xlim()
        cur_ylim = ax.get_ylim()
        xdata = event.xdata
        ydata = event.ydata
        if xdata is None or ydata is None:
            return

        width = cur_xlim[1] - cur_xlim[0]
        height = cur_ylim[1] - cur_ylim[0]
        new_width = width * scale_factor
        new_height = height * scale_factor
        relx = (xdata - cur_xlim[0]) / width
        rely = (ydata - cur_ylim[0]) / height

        new_xmin = xdata - new_width * relx
        new_xmax = xdata + new_width * (1 - relx)
        new_ymin = ydata - new_height * rely
        new_ymax = ydata + new_height * (1 - rely)

        if ax == self.ax_graph:
            self.graph_xlim = (new_xmin, new_xmax)
            self.graph_ylim = (new_ymin, new_ymax)
            self.ax_graph.set_xlim(*self.graph_xlim)
            self.ax_graph.set_ylim(*self.graph_ylim)
        elif ax == self.ax_ball:
            self.ball_xlim = (new_xmin, new_xmax)
            self.ball_ylim = (new_ymin, new_ymax)
            self.ax_ball.set_xlim(*self.ball_xlim)
            self.ax_ball.set_ylim(*self.ball_ylim)

        self.fig.canvas.draw_idle()

    # ---------- text box callbacks & button callbacks ----------

    def on_n_submit(self, text):
        try:
            n_val = int(text)
            if n_val < 1:
                n_val = 1
            self.er_n = n_val
        except ValueError:
            self.textbox_n.set_val(str(self.er_n))
        self.redraw_all()

    def on_p_submit(self, text):
        try:
            p_val = float(text)
            if p_val < 0.0:
                p_val = 0.0
            if p_val > 1.0:
                p_val = 1.0
            self.er_p = p_val
        except ValueError:
            self.textbox_p.set_val(f"{self.er_p:.3f}")
        self.redraw_all()

    def on_r_submit(self, text):
        try:
            r_val = int(text)
            if r_val < 0:
                r_val = 0
            self.ball_radius = r_val
        except ValueError:
            self.textbox_r.set_val(str(self.ball_radius))
        self.redraw_all()

    def on_button_generate(self, event):
        self.generate_er_graph()

    def on_button_clear(self, event):
        self.clear_graph()

    def on_button_star(self, event):
        self.generate_star_graph()

    def on_button_complete(self, event):
        self.generate_complete_graph()

    def on_button_ring(self, event):
        self.generate_ring_graph()

    # ---------- clear + external graph loading ----------

    def clear_graph(self):
        self.G = nx.Graph()
        self.pos = {}
        self.next_node_id = 0
        self.selected_node = None
        self.ball_nodes = None
        self.graph_xlim = (0, 1)
        self.graph_ylim = (0, 1)
        self.ball_xlim = (0, 1)
        self.ball_ylim = (0, 1)
        self.invalidate_eigs()
        self.redraw_all()

    def set_graph(self, G, pos=None):
        self.G = nx.Graph(G)
        if pos is None:
            pos = nx.spring_layout(self.G)
        self.pos = self.normalize_positions(pos)

        self.graph_xlim = (0, 1)
        self.graph_ylim = (0, 1)
        self.ball_xlim = (0, 1)
        self.ball_ylim = (0, 1)

        self.next_node_id = 0
        if self.G.nodes:
            try:
                self.next_node_id = max(self.G.nodes) + 1
            except TypeError:
                self.next_node_id = len(self.G.nodes)

        self.selected_node = None
        self.ball_nodes = None
        self.invalidate_eigs()
        self.redraw_all()


if __name__ == "__main__":
    gui = GraphEigenGUI()
    plt.show()
