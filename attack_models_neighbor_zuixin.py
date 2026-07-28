import time
import numpy as np
import networkx as nx
from scipy.sparse.linalg import eigsh
from functools import wraps
import warnings
import domirank as dr
import random
import heapq
from typing import List, Tuple, Set, Dict, Optional
import os
import sys

# 配置参数
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# 装饰器与工具函数
def timing_decorator(func):
    """测量函数执行时间的装饰器"""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"{func.__name__} 执行时间: {end-start:.2f}秒")
        return result

    return wrapper


def lcc(graph):
    """计算最大连通分量的大小"""
    try:
        if isinstance(graph, nx.Graph):
            if graph.number_of_nodes() == 0:
                return 0
            return max(len(c) for c in nx.connected_components(graph))
        else:
            raise TypeError("只支持NetworkX图类型")
    except Exception as e:
        print(f"lcc 错误: {str(e)}")
        return 0


def high_degree_neighbor_attack(G, n):
    """
    度中心性攻击（动态重计算），每步在全图上计算度中心性。
    """
    g = G.copy()
    total_nodes = n
    lcc_sizes = [1.0]
    removed_counts = [0]
    removed_nodes = set()

    while True:
        if g.number_of_nodes() <= 1:
            break

        # 在全图上计算度中心性
        degrees = dict(g.degree())
        if not degrees:
            break
        target_node = max(degrees, key=degrees.get)

        # 收集闭邻域（在当前图中）
        to_remove = {target_node} | set(g.neighbors(target_node))
        to_remove = {node for node in to_remove if node not in removed_nodes}
        if not to_remove:
            break

        g.remove_nodes_from(to_remove)
        removed_nodes.update(to_remove)
        removed_counts.append(len(removed_nodes))

        current_lcc = lcc(g)
        lcc_sizes.append(current_lcc / total_nodes if total_nodes > 0 else 0.0)
        if current_lcc <= 1:
            break

    return lcc_sizes, removed_counts


def high_bt_neighbor_attack(G, n):
    """
    介数中心性攻击（静态排序），每步在全图排序后持续攻击。
    """
    # 一次性计算介数中心性
    betweenness = nx.betweenness_centrality(G, normalized=True)
    if not betweenness:
        return [1.0], [0]
    attack_order = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)
    attack_order = [node for node, _ in attack_order]

    g_sim = G.copy()
    total_nodes = n
    lcc_sizes = [1.0]
    removed_counts = [0]
    removed_nodes = set()

    for target_node in attack_order:
        if not g_sim.has_node(target_node):
            continue

        # 删除闭邻域（全图图上直接执行）
        to_remove = {target_node} | set(g_sim.neighbors(target_node))
        to_remove = {node for node in to_remove if node not in removed_nodes}
        if not to_remove:
            continue

        g_sim.remove_nodes_from(to_remove)
        removed_nodes.update(to_remove)
        removed_counts.append(len(removed_nodes))

        current_lcc = lcc(g_sim)
        lcc_sizes.append(current_lcc / total_nodes if total_nodes > 0 else 0.0)
        if current_lcc <= 1:
            break

    return lcc_sizes, removed_counts


def collective_influence_neighbor_attack(G, n):
    """
    集体影响力攻击（动态重计算），每步在全图上计算CI值。
    """
    g = G.copy()
    total_nodes = n
    lcc_sizes = [1.0]
    removed_counts = [0]
    removed_nodes = set()

    while True:
        if g.number_of_nodes() <= 1:
            break

        # 在全图上计算CI
        ci_values = {}
        for node in g.nodes():
            t = max(0, g.degree(node) - 1)
            ci = sum(t * max(0, g.degree(neighbor) - 1) for neighbor in g.neighbors(node))
            ci_values[node] = ci
        if not ci_values:
            break
        target_node = max(ci_values, key=ci_values.get)

        to_remove = {target_node} | set(g.neighbors(target_node))
        to_remove = {node for node in to_remove if node not in removed_nodes}
        if not to_remove:
            break

        g.remove_nodes_from(to_remove)
        removed_nodes.update(to_remove)
        removed_counts.append(len(removed_nodes))

        current_lcc = lcc(g)
        lcc_sizes.append(current_lcc / total_nodes if total_nodes > 0 else 0.0)
        if current_lcc <= 1:
            break

    return lcc_sizes, removed_counts


def pagerank_neighbor_attack(G, n):
    """
    PageRank攻击（动态重计算），每步在全图上计算PageRank。
    """
    g = G.copy()
    total_nodes = n
    lcc_sizes = [1.0]
    removed_counts = [0]
    removed_nodes = set()

    while True:
        if g.number_of_nodes() <= 1:
            break

        # 在全图上计算PageRank
        try:
            pr = nx.pagerank(g, alpha=0.85)
        except nx.PowerIterationFailedConvergence:
            degrees = dict(g.degree())
            target_node = max(degrees, key=degrees.get) if degrees else None
        else:
            target_node = max(pr, key=pr.get) if pr else None

        if target_node is None:
            break

        to_remove = {target_node} | set(g.neighbors(target_node))
        to_remove = {node for node in to_remove if node not in removed_nodes}
        if not to_remove:
            break

        g.remove_nodes_from(to_remove)
        removed_nodes.update(to_remove)
        removed_counts.append(len(removed_nodes))

        current_lcc = lcc(g)
        lcc_sizes.append(current_lcc / total_nodes if total_nodes > 0 else 0.0)
        if current_lcc <= 1:
            break

    return lcc_sizes, removed_counts


def domirank_attack(G, n):
    """
    DomiRank 中心性攻击（固定全局顺序，闭邻域删除）。
    先在全图上计算 DomiRank 中心性，得到固定排序，然后按该顺序依次删除每个节点及其所有邻居。
    """
    # 重标记并计算 DomiRank
    g = G.copy()
    g, node_map = dr.relabel_nodes(g, yield_map=True)
    try:
        GAdj = nx.to_scipy_sparse_array(g, dtype=np.float32, format='csr')
    except AttributeError:
        GAdj = nx.to_scipy_sparse_matrix(g, dtype=np.float32, format='csr')
    try:
        success, centrality = dr.domirank(GAdj, analytical=True, sigma=-1)
        if not success:
            success, centrality = dr.domirank(GAdj, analytical=False, sigma=-1)
    except Exception as e:
        print(f"DomiRank 计算异常: {e}")
        return [1.0], [0]
    if not success:
        print("DomiRank 计算失败")
        return [1.0], [0]

    # 生成固定攻击顺序（全局排序，默认从高到低）
    attack_order_new = dr.generate_attack(centrality)
    attack_order = [node_map[nid] for nid in attack_order_new if nid in node_map]

    # 初始化模拟图
    g_sim = G.copy()
    total_nodes = G.number_of_nodes()  # 原始节点总数
    lcc_sizes = [1.0]                  # 初始 LCC 相对大小
    removed_counts = [0]               # 累计移除节点数
    removed_nodes = set()

    # 按固定顺序依次攻击
    for node in attack_order:
        if node in removed_nodes:
            continue                     # 已被之前的攻击移除，跳过

        # 收集闭邻域（目标节点及其当前所有邻居）
        neighbors = set(g_sim.neighbors(node))
        to_remove = {node} | neighbors
        # 过滤掉已经移除的节点（其实 remove_nodes_from 会自动忽略，但为了清晰可加）
        to_remove = {nd for nd in to_remove if nd not in removed_nodes}
        if not to_remove:
            continue

        # 执行移除
        g_sim.remove_nodes_from(to_remove)
        removed_nodes.update(to_remove)

        # 记录本轮攻击后的状态
        removed_counts.append(len(removed_nodes))
        current_lcc = lcc(g_sim)
        lcc_sizes.append(current_lcc / total_nodes if total_nodes > 0 else 0.0)

        # 提前终止：最大连通分量已 <= 1
        if current_lcc <= 1:
            break
    return lcc_sizes, removed_counts
# GND攻击（修改版：找出边界后随机删除一个节点和他的邻居）

def gnd_with_neighbors(G, n):
    """GND（确定性版本）：每轮在当前LCC上找边界，按节点ID顺序删除边界节点及其邻居。"""
    g_nx = G.copy()
    total_nodes = g_nx.number_of_nodes()
    lcc_sizes = [1.0]
    removed_counts = [0]
    removed_nodes = set()

    while True:
        if g_nx.number_of_nodes() == 0:
            break
        if lcc(g_nx) <= 1:
            break

        comps = list(nx.connected_components(g_nx))
        if not comps:
            break
        LCC_nodes = max(comps, key=len)
        LCC_subgraph = g_nx.subgraph(LCC_nodes)

        L = nx.laplacian_matrix(LCC_subgraph)
        n_local = L.shape[0]
        if n_local <= 2:
            L_dense = L.astype(np.float64).toarray()
            vals, vecs = np.linalg.eigh(L_dense)
            order = np.argsort(vals)
            fiedler_idx = 1 if n_local > 1 else 0
            Fiedler = vecs[:, order[fiedler_idx]]
        else:
            _, eigenvectors = eigsh(
                L.astype(np.float64), k=2, which="SM", maxiter=10000, tol=1e-4
            )
            Fiedler = eigenvectors[:, 1]

        node_index = {v: i for i, v in enumerate(LCC_subgraph.nodes())}
        H = nx.Graph()
        for u, v in LCC_subgraph.edges():
            if Fiedler[node_index[u]] * Fiedler[node_index[v]] <= 0.0:
                H.add_edge(u, v)
        if H.number_of_nodes() == 0:
            break

        # 按节点ID排序，实现确定性删除
        boundary_nodes = sorted(list(H.nodes()))
        
        for target in boundary_nodes:
            if not g_nx.has_node(target):
                continue

            current_removed = set()
            if target not in removed_nodes:
                current_removed.add(target)
                current_removed.update(g_nx.neighbors(target))
            
            if current_removed:
                # 确保只移除图中实际存在的节点
                actual_removed = current_removed.intersection(g_nx.nodes())
                g_nx.remove_nodes_from(actual_removed)
                removed_nodes.update(actual_removed)
                removed_counts.append(len(removed_nodes))
                lcc_sizes.append(lcc(g_nx) / total_nodes)

    return lcc_sizes, removed_counts


# 谱闭邻域SNA（按"节点+邻居"一次动作），基于主特征向量优化版本
def spectral_neighbor_attack(G, n, max_iter=200, tol=1e-6):
    """
    SNA：每次在当前最大联通分量上，用幂法估计主特征向量 u，
    对每个节点按 score = sum(u_i^2, i∈N[v]) / |N[v]| 评分，选择闭邻域删除。
    """
    g_nx = G.copy()

    total_nodes = g_nx.number_of_nodes()
    lcc_sizes = [1.0]
    removed_counts = [0]
    removed_nodes = set()

    def leading_eigenvector_adj(subgraph):
        nodes = list(subgraph.nodes())
        if not nodes:
            return {}, nodes
        # 使用稀疏邻接矩阵求主特征向量（更准确/稳健）
        # NetworkX 3.x 移除了 to_scipy_sparse_matrix，这里做兼容处理
        try:
            A = nx.to_scipy_sparse_array(
                subgraph, nodelist=nodes, dtype=np.float64, format="csr"
            )
            import scipy.sparse as sp
            A = sp.csr_matrix(A)
        except AttributeError:
            A = nx.to_scipy_sparse_matrix(subgraph, nodelist=nodes, dtype=np.float64, format="csr")
        try:
            _, vecs = eigsh(A, k=1, which="LA")
            u = vecs[:, 0]
            norm = np.linalg.norm(u)
            if norm > 0:
                u = u / norm
            u_dict = {nodes[i]: float(u[i]) for i in range(len(nodes))}
        except Exception:
            # 不回退，返回空以终止本轮
            return {}, nodes
        return u_dict, nodes

    while True:
        if g_nx.number_of_nodes() == 0:
            break
        current_lcc_size = lcc(g_nx)
        if current_lcc_size <= 1:
            break

        components = list(nx.connected_components(g_nx))
        if not components:
            break
        LCC_nodes = max(components, key=len)
        LCC_subgraph = g_nx.subgraph(LCC_nodes)

        u_dict, nodes_list = leading_eigenvector_adj(LCC_subgraph)
        if not nodes_list:
            break

        best_score = -1.0
        best_closed_nbhd = None
        for v in nodes_list:
            nbhd = list(LCC_subgraph.neighbors(v)) + [v]
            if not nbhd:
                continue
            score = sum(u_dict.get(w, 0.0) ** 2 for w in nbhd) / len(nbhd)
            if score > best_score:
                best_score = score
                best_closed_nbhd = set(nbhd)

        if best_closed_nbhd is None:
            break

        to_remove = best_closed_nbhd - removed_nodes
        if to_remove:
            g_nx.remove_nodes_from(to_remove)
            removed_nodes.update(to_remove)
            removed_counts.append(len(removed_nodes))
            lcc_sizes.append(lcc(g_nx) / total_nodes)

    return lcc_sizes, removed_counts


def finder_neighbor_attack(G, n, finder_model_path, step_ratio=0.01):
    """FINDER 动态批量攻击：每步在当前图上重算 Q 值，选 top-step_ratio% 节点删除闭邻域，迭代直到瓦解。"""
    if not finder_model_path:
        raise FileNotFoundError("FINDER model path not provided")

    g = G.copy()
    total_nodes = n
    lcc_sizes = [1.0]
    removed_counts = [0]
    removed_nodes = set()

    finder_nd_dir = os.path.dirname(os.path.dirname(finder_model_path))
    sys.path.insert(0, finder_nd_dir)
    try:
        from FINDER import FINDER
        import tensorflow as tf
    except ImportError:
        raise ImportError("FINDER module not found. Run from finder_tf1 environment.")
    tf.reset_default_graph()
    dqn = FINDER()
    dqn.LoadModel(finder_model_path)

    step = max(1, int(step_ratio * total_nodes))

    while True:
        if g.number_of_nodes() <= 1:
            break
        current_lcc_val = lcc(g)
        if current_lcc_val <= 1:
            break

        g_int = nx.convert_node_labels_to_integers(g)
        g_finder = dqn.GenNetwork(g_int)
        orig_ids = sorted(g.nodes())

        env = dqn.env_list[0]
        env.s0(g_finder)
        list_pred = dqn.PredictWithCurrentQNet([env.graph], [env.action_list])[0]

        top_k_local = np.argsort(-list_pred)[:step]

        for local_idx in top_k_local:
            if g.number_of_nodes() <= 1:
                break
            target = orig_ids[local_idx]
            if target in removed_nodes or not g.has_node(target):
                continue
            to_remove = {target} | set(g.neighbors(target))
            to_remove = {nd for nd in to_remove if nd not in removed_nodes}
            if not to_remove:
                continue
            g.remove_nodes_from(to_remove)
            removed_nodes.update(to_remove)
            removed_counts.append(len(removed_nodes))
            current_lcc_val = lcc(g)
            lcc_sizes.append(current_lcc_val / total_nodes if total_nodes > 0 else 0.0)
            if current_lcc_val <= 1:
                break

    return lcc_sizes, removed_counts





def ve_neighbor_attack(G, n):
    g = nx.convert_node_labels_to_integers(G.copy())
    g.remove_edges_from(nx.selfloop_edges(g))
    total_nodes = g.number_of_nodes()
    lcc_sizes = [1.0]
    removed_counts = [0]
    removed_nodes = set()

    A = nx.adjacency_matrix(g, nodelist=sorted(g.nodes())).todense()
    L = np.diag(np.array(np.sum(A, axis=1)).flatten()) - A
    N = g.number_of_nodes()

    eigValue, eigVector = np.linalg.eigh(L)
    eigValue = eigValue.real
    eigVector = eigVector.real

    num_components = nx.number_connected_components(g)
    lambda2 = eigValue[num_components]
    gap = 100
    a = list(np.linspace(0, 5 / lambda2, gap))
    b = list(np.linspace(a[-1], 10 / lambda2, gap))
    belta = a[0:-1] + b

    S = np.zeros(len(belta))
    for i in range(len(belta)):
        bv = belta[i]
        Z_ = np.sum(np.exp(eigValue * -bv))
        t = -bv * eigValue
        S[i] = -np.sum(np.exp(t) * (t / np.log(2) - np.log2(Z_)) / Z_)

    lambda_ral = np.zeros((N, N))
    for v_id in range(N):
        neibor = list(g.neighbors(v_id))
        kx = g.degree(v_id)
        neibor_idx = sorted(neibor + [v_id])
        A_loc = A[neibor][:, neibor]
        N_loc = kx + np.sum(A_loc) / 2
        weight = 2 * N_loc / (kx * (kx + 1))
        if weight == 1:
            lambda_ral[v_id] = eigValue
        else:
            dA = weight - A[neibor_idx][:, neibor_idx]
            dA = dA - np.diag([weight] * (kx + 1))
            dL = np.diag(np.array(np.sum(dA, axis=1)).flatten()) - dA
            for j in range(N):
                t__ = eigVector[neibor_idx, j].T @ dL @ eigVector[neibor_idx, j]
                if isinstance(t__, float):
                    lambda_ral[v_id, j] = eigValue[j] + t__
                else:
                    lambda_ral[v_id, j] = eigValue[j] + t__[0, 0]

    E = np.zeros((len(belta), N))
    for x in range(N):
        xl_ = lambda_ral[x, :]
        for i in range(len(belta)):
            bv = belta[i]
            Z_ = np.sum(np.exp(-bv * xl_))
            t = -bv * xl_
            E[i, x] = -np.sum(np.exp(t) * (t / np.log(2) - np.log2(Z_)) / Z_) - S[i]

    VE = np.min(E, axis=0)
    attack_order = np.argsort(VE)

    g_sim = g.copy()
    for node in attack_order:
        if node in removed_nodes:
            continue
        to_remove = {node} | set(g_sim.neighbors(node))
        to_remove = {nd for nd in to_remove if nd not in removed_nodes}
        if not to_remove:
            continue
        g_sim.remove_nodes_from(to_remove)
        removed_nodes.update(to_remove)
        removed_counts.append(len(removed_nodes))
        current_lcc = lcc(g_sim)
        lcc_sizes.append(current_lcc / total_nodes if total_nodes > 0 else 0.0)
        if current_lcc <= 1:
            break
    return lcc_sizes, removed_counts


def horw_neighbor_attack(G, n, s=0.8):
    g = G.copy()
    total_nodes = n
    lcc_sizes = [1.0]
    removed_counts = [0]
    removed_nodes = set()

    # --- standard RW transition matrix (column-stochastic) ---
    node_num = g.number_of_nodes()
    c_matrix = np.zeros((node_num, node_num))
    for i in range(node_num):
        deg = g.degree(i)
        if deg > 0:
            for j in g.neighbors(i):
                c_matrix[j, i] = 1.0 / deg

    # --- hypergraph RW transition matrix ---
    cliques = list(nx.find_cliques(g))
    node_list = sorted(g.nodes())
    n_nodes = len(node_list)
    n_cliques = len(cliques)
    a_matrix = np.zeros((n_cliques, n_nodes))
    for i, c in enumerate(cliques):
        for v in c:
            a_matrix[i, node_list.index(v)] = 1

    row_sum = np.zeros(n_cliques)
    col_sum = np.zeros(n_nodes)
    for i in range(n_cliques):
        srow = a_matrix[i].sum()
        if srow > 0:
            row_sum[i] = 1.0 / srow
    for j in range(n_nodes):
        scol = a_matrix[:, j].sum()
        if scol > 0:
            col_sum[j] = 1.0 / scol

    u_matrix = a_matrix @ np.diag(col_sum)
    v_matrix = a_matrix.T @ np.diag(row_sum)
    w_matrix = v_matrix @ u_matrix
    for j in range(n_nodes):
        csum = w_matrix[:, j].sum()
        if csum > 0:
            w_matrix[:, j] /= csum

    # --- mixed transition matrix ---
    mix = s * c_matrix + (1 - s) * w_matrix

    # --- power iteration for stationary distribution ---
    pi = np.ones(node_num) / node_num
    pi = mix @ pi
    for _ in range(10000):
        pi_next = mix @ pi
        err = np.linalg.norm(pi_next - pi, ord=2)
        pi = pi_next
        if err < 1e-8:
            break

    attack_order = np.argsort(pi)[::-1]

    g_sim = G.copy()
    for node in attack_order:
        if node in removed_nodes:
            continue
        to_remove = {int(node)} | set(g_sim.neighbors(int(node)))
        to_remove = {nd for nd in to_remove if nd not in removed_nodes}
        if not to_remove:
            continue
        g_sim.remove_nodes_from(to_remove)
        removed_nodes.update(to_remove)
        removed_counts.append(len(removed_nodes))
        current_lcc = lcc(g_sim)
        lcc_sizes.append(current_lcc / total_nodes if total_nodes > 0 else 0.0)
        if current_lcc <= 1:
            break
    return lcc_sizes, removed_counts


@timing_decorator
def run_all_attacks(G, n, repeat_methods=None, random_seed=12345, finder_model_path=None):
    if repeat_methods is None:
        repeat_methods = {}

    attack_functions = {
        'HD': high_degree_neighbor_attack,
        'HB': high_bt_neighbor_attack,
        'CI': collective_influence_neighbor_attack,
        'PR': pagerank_neighbor_attack,
        'DR': domirank_attack,
        'GND': gnd_with_neighbors,
        'FINDER': lambda G, n: finder_neighbor_attack(G, n, finder_model_path),
        'VE': ve_neighbor_attack,
        'HoRW': horw_neighbor_attack,
        'SNA': spectral_neighbor_attack,
    }

    attack_names = list(attack_functions.keys())

    results = {}
    removed_counts = {}
    execution_times = {}
    per_run = {}

    for name in attack_names:
        func = attack_functions[name]
        try:
            # --- Handle Repeated Runs (for RA) ---
            repeats = int(repeat_methods.get(name, 1))
            if name == "random_with_neighbors" and repeats > 1:
                runs = []
                start_all = time.time()
                for r in range(repeats):
                    np.random.seed(random_seed + r)
                    random.seed(random_seed + r)
                    lcc_sizes, counts = func(G, n)
                    runs.append({"lcc_sizes": lcc_sizes, "removed_counts": counts})

                results[name] = runs[0]["lcc_sizes"]
                removed_counts[name] = runs[0]["removed_counts"]
                total_time = time.time() - start_all
                execution_times[name] = total_time / repeats
                per_run[name] = runs
                print(
                    f"{name} repeated {repeats} runs, total time: {total_time:.2f}s, avg per run: {execution_times[name]:.2f}s"
                )
                continue  # Skip to next method in the loop

            # --- Standard Single Run for all other algorithms ---
            start_time = time.time()

            lcc_sizes, counts = func(G, n)

            exec_time = time.time() - start_time
            results[name] = lcc_sizes
            removed_counts[name] = counts
            execution_times[name] = exec_time
            print(
                f"{name} attack completed, time: {exec_time:.2f}s, total removed: {counts[-1] if counts else 0}"
            )

        except Exception as e:
            print(f"\n!!! {name} attack failed: {e} !!!")
            import traceback

            traceback.print_exc()
            results[name] = [0.0]
            removed_counts[name] = [0]
            execution_times[name] = 0.0
            per_run[name] = {}

    return results, removed_counts, execution_times, per_run
