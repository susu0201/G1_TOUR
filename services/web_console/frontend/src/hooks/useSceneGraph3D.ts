import { useCallback, useEffect, useMemo, useState } from 'react';
import type { SceneNode3D, SceneNodeLayerFilter } from '../types/console';
import { consoleApi } from '../services/api';
import { getSceneNodeDisplayName, getSceneNodeKind } from '../utils/sceneGraph3d';

interface UseSceneGraph3DOptions {
  refreshKey?: string;
  onNotify: (msg: string, level?: 'info' | 'success' | 'warn' | 'error') => void;
  onAfterPromote?: () => Promise<void> | void;
  onAfterMutate?: () => Promise<void> | void;
}

/** Shared hook managing 3D Scene Graph nodes, semantic search, promotion, cleanup, and Agent navigation. */
export function useSceneGraph3D({
  refreshKey = '',
  onNotify,
  onAfterPromote,
  onAfterMutate,
}: UseSceneGraph3DOptions) {
  const [nodes, setNodes] = useState<SceneNode3D[]>([]);
  const [loading, setLoading] = useState(false);
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<SceneNodeLayerFilter>('all');
  const [searching, setSearching] = useState(false);
  const [hasActiveSearch, setHasActiveSearch] = useState(false);
  const [highlightedNodeIds, setHighlightedNodeIds] = useState<string[]>([]);
  const [nodeScores, setNodeScores] = useState<Record<string, number>>({});
  const [selectedNode, setSelectedNode] = useState<SceneNode3D | null>(null);
  const [promoting, setPromoting] = useState(false);
  const [navigating, setNavigating] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [clearing, setClearing] = useState(false);

  const refreshNodes = useCallback(async () => {
    setLoading(true);
    try {
      const res = await consoleApi.listSceneGraph3DNodes();
      const nextNodes = Array.isArray(res?.nodes) ? res.nodes : [];
      setNodes(nextNodes);
      setSelectedNode((prev) => {
        if (!prev) return null;
        return nextNodes.find((n) => n.node_id === prev.node_id) ?? prev;
      });
    } catch {
      // Scene graph 3D endpoint may be empty or offline in standalone mode
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshNodes();
  }, [refreshNodes, refreshKey]);

  const counts = useMemo(() => {
    let verified = 0;
    let openVocab = 0;
    for (const node of nodes) {
      if (getSceneNodeKind(node) === 'verified_poi') verified += 1;
      else openVocab += 1;
    }
    return {
      all: nodes.length,
      verified_poi: verified,
      open_vocab_3d: openVocab,
    };
  }, [nodes]);

  const clearSearch = useCallback(() => {
    setQuery('');
    setHasActiveSearch(false);
    setHighlightedNodeIds([]);
    setNodeScores({});
  }, []);

  const searchNodes = useCallback(
    async (rawQuery: string) => {
      const trimmed = rawQuery.trim();
      if (!trimmed) {
        clearSearch();
        return;
      }
      setSearching(true);
      try {
        const res = await consoleApi.querySceneGraph3D({ query: trimmed, top_k: 12 });
        const hits = Array.isArray(res?.hits) ? res.hits : [];
        const ids: string[] = [];
        const scores: Record<string, number> = {};
        const hitNodesById = new Map<string, SceneNode3D>();
        for (const h of hits) {
          if (!h?.node?.node_id) continue;
          ids.push(h.node.node_id);
          scores[h.node.node_id] = h.score;
          hitNodesById.set(h.node.node_id, h.node);
        }
        setHighlightedNodeIds(ids);
        setNodeScores(scores);
        setHasActiveSearch(true);
        if (hits.length > 0) {
          // Ensure any newly returned nodes are present in the local canvas node list
          setNodes((prev) => {
            const seen = new Set(prev.map((n) => n.node_id));
            const extra = [...hitNodesById.values()].filter((n) => !seen.has(n.node_id));
            return extra.length > 0 ? [...prev, ...extra] : prev;
          });
          setSelectedNode(hits[0].node);
          onNotify(`语义检索命中 ${hits.length} 个 3D 节点`, 'info');
        } else {
          onNotify(`未检索到匹配“${trimmed}”的 3D 物体节点`, 'warn');
        }
      } catch (err) {
        onNotify(err instanceof Error ? err.message : '3D 场景图语义检索失败', 'error');
      } finally {
        setSearching(false);
      }
    },
    [clearSearch, onNotify]
  );

  const promoteNode = useCallback(
    async (node: SceneNode3D) => {
      setPromoting(true);
      try {
        const res = await consoleApi.promoteSceneGraphNode(node.node_id);
        const updatedNode = res.node;
        if (updatedNode) {
          setNodes((prev) =>
            prev.map((item) => (item.node_id === updatedNode.node_id ? updatedNode : item))
          );
          setSelectedNode(updatedNode);
        }
        await refreshNodes();
        await onAfterPromote?.();
        onNotify(
          res.message || `已将「${getSceneNodeDisplayName(node)}」晋升为讲解 POI`,
          res.success === false ? 'warn' : 'success'
        );
      } catch (err) {
        onNotify(err instanceof Error ? err.message : '晋升为讲解 POI 失败', 'error');
      } finally {
        setPromoting(false);
      }
    },
    [onAfterPromote, onNotify, refreshNodes]
  );

  const navigateToNode = useCallback(
    async (node: SceneNode3D) => {
      setNavigating(true);
      try {
        const res = await consoleApi.navigateToSceneGraphNode(node.node_id);
        const msg =
          res?.result?.message || `已指派 Agent 前往「${getSceneNodeDisplayName(node)}」`;
        onNotify(msg, res?.result?.success === false ? 'warn' : 'success');
      } catch (err) {
        onNotify(err instanceof Error ? err.message : '指派 Agent 前往失败', 'error');
      } finally {
        setNavigating(false);
      }
    },
    [onNotify]
  );

  const deleteNode = useCallback(
    async (node: SceneNode3D) => {
      setDeleting(true);
      try {
        const res = await consoleApi.deleteSceneGraphNode(node.node_id);
        setNodes((prev) => prev.filter((item) => item.node_id !== node.node_id));
        setSelectedNode((prev) => (prev?.node_id === node.node_id ? null : prev));
        setHighlightedNodeIds((prev) => prev.filter((id) => id !== node.node_id));
        await refreshNodes();
        await onAfterMutate?.();
        onNotify(
          res.message || `已删除误检节点「${getSceneNodeDisplayName(node)}」`,
          res.success === false ? 'warn' : 'success'
        );
      } catch (err) {
        onNotify(err instanceof Error ? err.message : '删除误检节点失败', 'error');
      } finally {
        setDeleting(false);
      }
    },
    [onAfterMutate, onNotify, refreshNodes]
  );

  const clearOpenVocabNodes = useCallback(async () => {
    setClearing(true);
    try {
      const res = await consoleApi.clearOpenVocabSceneNodes();
      setNodes((prev) => prev.filter((item) => getSceneNodeKind(item) === 'verified_poi'));
      setSelectedNode((prev) =>
        prev && getSceneNodeKind(prev) === 'verified_poi' ? prev : null
      );
      setHighlightedNodeIds([]);
      setNodeScores({});
      await refreshNodes();
      await onAfterMutate?.();
      onNotify(
        res.message || `已清空 ${res.cleared ?? 0} 个开放词汇误检节点`,
        res.success === false ? 'warn' : 'success'
      );
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '清空开放词汇误检节点失败', 'error');
    } finally {
      setClearing(false);
    }
  }, [onAfterMutate, onNotify, refreshNodes]);

  return {
    nodes,
    loading,
    query,
    setQuery,
    filter,
    setFilter,
    searching,
    hasActiveSearch,
    highlightedNodeIds,
    nodeScores,
    selectedNode,
    setSelectedNode,
    promoting,
    navigating,
    deleting,
    clearing,
    counts,
    refreshNodes,
    searchNodes,
    clearSearch,
    promoteNode,
    navigateToNode,
    deleteNode,
    clearOpenVocabNodes,
  };
}
