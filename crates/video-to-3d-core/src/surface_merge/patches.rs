//! Which patch and original component every vertex and triangle belongs to, and
//! which of them surface fusion proved to meet.

use crate::{EvidenceOrigin, MeshTriangle, ReconstructionControl};
use std::collections::{BTreeSet, HashMap};

/// Patches and connected components of the mesh as it was triangulated.
///
/// Components are built from ORIGINAL patch topology, before remapping any
/// accepted seam vertices. One accepted correspondence does not authorize
/// deleting an unrelated disconnected island from the same two cameras.
pub(super) struct PatchTopology<'a> {
    membership: &'a [Option<usize>],
    component_by_vertex: Vec<usize>,
    pub component_by_triangle: Vec<usize>,
    /// Each triangle belongs to the patch of its own vertices (patches are
    /// triangulated independently, so all three agree).
    pub patch_of: Vec<Option<usize>>,
    /// Patches by priority: more triangles first, then the lower index.
    pub order: Vec<usize>,
    rank: HashMap<usize, usize>,
}

impl<'a> PatchTopology<'a> {
    /// `None` when canceled.
    pub(super) fn new(
        triangles: &[MeshTriangle],
        membership: &'a [Option<usize>],
        control: &mut ReconstructionControl<'_>,
    ) -> Option<Self> {
        let mut parent: Vec<usize> = (0..membership.len()).collect();
        for triangle in triangles {
            if control.is_canceled() {
                return None;
            }
            let group = membership[triangle.a];
            if group.is_none() || group != membership[triangle.b] || group != membership[triangle.c]
            {
                continue;
            }
            let representative = find(&mut parent, triangle.a);
            for vertex in [triangle.b, triangle.c] {
                let root = find(&mut parent, vertex);
                parent[root] = representative;
            }
        }
        let component_by_vertex: Vec<usize> = (0..membership.len())
            .map(|vertex| find(&mut parent, vertex))
            .collect();
        let component_by_triangle = triangles
            .iter()
            .map(|triangle| component_by_vertex[triangle.a])
            .collect();
        let patch_of: Vec<Option<usize>> = triangles.iter().map(|t| membership[t.a]).collect();
        let mut triangle_counts: HashMap<usize, usize> = HashMap::new();
        for patch in patch_of.iter().flatten() {
            *triangle_counts.entry(*patch).or_default() += 1;
        }
        let mut order: Vec<usize> = triangle_counts.keys().copied().collect();
        order.sort_by(|a, b| triangle_counts[b].cmp(&triangle_counts[a]).then(a.cmp(b)));
        let rank = order
            .iter()
            .enumerate()
            .map(|(rank, patch)| (*patch, rank))
            .collect();
        Some(Self {
            membership,
            component_by_vertex,
            component_by_triangle,
            patch_of,
            order,
            rank,
        })
    }

    pub(super) fn group_of(&self, vertex: usize) -> Option<usize> {
        self.membership.get(vertex).copied().flatten()
    }

    /// One more than the highest support group.
    pub(super) fn group_count(&self) -> usize {
        self.membership
            .iter()
            .flatten()
            .max()
            .map_or(0, |group| group + 1)
    }

    fn rank_of(&self, vertex: usize) -> usize {
        self.group_of(vertex)
            .and_then(|group| self.rank.get(&group).copied())
            .unwrap_or(usize::MAX)
    }
}

/// The fusion pairs the merge accepts and the vertices they join.
///
/// The lower-priority side of each fused pair maps onto the higher-priority
/// side. A pair whose endpoints carry different evidence origins (geometric
/// versus revalidated completion) still proves the patches meet there, but its
/// vertices stay separate: sharing one index would relabel the dropped corner's
/// provenance.
pub(super) struct SharedVertices {
    /// The vertex each vertex is replaced by (itself when not fused).
    canonical: Vec<usize>,
    accepted_pairs: Vec<(usize, usize)>,
    pub fused_pairs: usize,
    pub provenance_separated_pairs: usize,
}

impl SharedVertices {
    /// `None` when canceled.
    pub(super) fn accept(
        pairs: &[(usize, usize)],
        topology: &PatchTopology<'_>,
        point_origins: &[Option<EvidenceOrigin>],
        control: &mut ReconstructionControl<'_>,
    ) -> Option<Self> {
        let points = topology.membership.len();
        let mut claimed = vec![false; points];
        let mut shared = Self {
            canonical: (0..points).collect(),
            accepted_pairs: Vec::new(),
            fused_pairs: 0,
            provenance_separated_pairs: 0,
        };
        for &(first, second) in pairs {
            if control.is_canceled() {
                return None;
            }
            if first >= points
                || second >= points
                || topology.group_of(first).is_none()
                || topology.group_of(first) == topology.group_of(second)
                || claimed[first]
                || claimed[second]
            {
                continue;
            }
            claimed[first] = true;
            claimed[second] = true;
            shared.accepted_pairs.push((first, second));
            if point_origins.get(first) != point_origins.get(second) {
                shared.provenance_separated_pairs += 1;
                continue;
            }
            let (keep, drop) =
                if (topology.rank_of(first), first) <= (topology.rank_of(second), second) {
                    (first, second)
                } else {
                    (second, first)
                };
            shared.canonical[drop] = keep;
            shared.fused_pairs += 1;
        }
        Some(shared)
    }

    /// Re-index the triangles onto the shared vertices. Re-indexed triangles
    /// keep their original corners (by the triangle's index before any
    /// removal), so their reference support stays observable. `None` when
    /// canceled.
    pub(super) fn reindex(
        &self,
        triangles: &mut [MeshTriangle],
        control: &mut ReconstructionControl<'_>,
    ) -> Option<Vec<(usize, [usize; 3])>> {
        let mut reindexed = Vec::new();
        for (index, triangle) in triangles.iter_mut().enumerate() {
            if control.is_canceled() {
                return None;
            }
            let original = [triangle.a, triangle.b, triangle.c];
            let mapped = original.map(|vertex| self.canonical[vertex]);
            // Never replace valid topology with a degenerate triangle.
            if mapped != original
                && mapped[0] != mapped[1]
                && mapped[1] != mapped[2]
                && mapped[0] != mapped[2]
            {
                [triangle.a, triangle.b, triangle.c] = mapped;
                reindexed.push((index, original));
            }
        }
        Some(reindexed)
    }
}

/// What the accepted pairs allow to own each other's overlap.
///
/// Only original components joined by a fusion-accepted pair may own each
/// other, in the image as in the 3D test: one seam pair between two patches
/// does not authorize deleting an unrelated island of the same cameras.
pub(super) struct PatchLinks {
    /// Both sides of every accepted pair between exactly two patches, by those
    /// patches: triangles there anchor the patches' relative depth scale (after
    /// remapping, triangles may refer to the kept side).
    anchors: HashMap<(usize, usize), BTreeSet<usize>>,
    /// Cluster of every linked component.
    cluster_of: HashMap<usize, usize>,
}

impl PatchLinks {
    pub(super) fn new(topology: &PatchTopology<'_>, shared: &SharedVertices) -> Self {
        let mut anchors: HashMap<(usize, usize), BTreeSet<usize>> = HashMap::new();
        let mut linked_components = BTreeSet::new();
        for &(a, b) in &shared.accepted_pairs {
            let (Some(left), Some(right)) = (topology.group_of(a), topology.group_of(b)) else {
                continue;
            };
            anchors
                .entry(ordered(left, right))
                .or_default()
                .extend([a, b]);
            linked_components.insert(ordered(
                topology.component_by_vertex[a],
                topology.component_by_vertex[b],
            ));
        }
        let mut parent: HashMap<usize, usize> = HashMap::new();
        for &(left, right) in &linked_components {
            let (left, right) = (
                cluster_root(&mut parent, left),
                cluster_root(&mut parent, right),
            );
            parent.insert(left, right);
        }
        let cluster_of = parent
            .keys()
            .copied()
            .collect::<Vec<_>>()
            .into_iter()
            .map(|component| (component, cluster_root(&mut parent, component)))
            .collect();
        Self {
            anchors,
            cluster_of,
        }
    }

    /// Whether two different original components are (transitively) linked.
    pub(super) fn components(&self, own: usize, other: usize) -> bool {
        own != other
            && self
                .cluster_of
                .get(&own)
                .is_some_and(|cluster| self.cluster_of.get(&other) == Some(cluster))
    }

    /// The seam vertices fusion accepted between two patches; `None` when they
    /// are not linked.
    pub(super) fn seam(&self, left: usize, right: usize) -> Option<&BTreeSet<usize>> {
        self.anchors.get(&ordered(left, right))
    }
}

/// How the retained triangles connect the patches after the merge.
pub(super) struct PatchConnectivity {
    pub cross_reference_triangles: usize,
    pub meshed_patches: usize,
    pub components: usize,
}

impl PatchConnectivity {
    /// `None` when canceled.
    pub(super) fn of(
        triangles: &[MeshTriangle],
        group_of: &dyn Fn(usize) -> Option<usize>,
        control: &mut ReconstructionControl<'_>,
    ) -> Option<Self> {
        let mut patches: BTreeSet<usize> = BTreeSet::new();
        let mut cross_reference_triangles = 0;
        let mut links = Vec::new();
        for triangle in triangles {
            if control.is_canceled() {
                return None;
            }
            let groups = [triangle.a, triangle.b, triangle.c].map(group_of);
            patches.extend(groups.iter().flatten());
            if groups.iter().any(|group| *group != groups[0]) {
                cross_reference_triangles += 1;
                let present: Vec<usize> = groups.iter().flatten().copied().collect();
                for pair in present.windows(2) {
                    links.push((pair[0], pair[1]));
                }
            }
        }
        let patches: Vec<usize> = patches.into_iter().collect();
        let mut parent: Vec<usize> = (0..patches.len()).collect();
        let slot = |group: usize| patches.binary_search(&group).ok();
        for (left, right) in links {
            if let (Some(left), Some(right)) = (slot(left), slot(right)) {
                let (left, right) = (find(&mut parent, left), find(&mut parent, right));
                parent[left] = right;
            }
        }
        let components = (0..patches.len())
            .filter(|index| find(&mut parent, *index) == *index)
            .count();
        Some(Self {
            cross_reference_triangles,
            meshed_patches: patches.len(),
            components,
        })
    }
}

fn ordered(left: usize, right: usize) -> (usize, usize) {
    (left.min(right), left.max(right))
}

fn cluster_root(parent: &mut HashMap<usize, usize>, node: usize) -> usize {
    let mut root = node;
    while let Some(&next) = parent.get(&root).filter(|&&next| next != root) {
        root = next;
    }
    parent.insert(node, root);
    root
}

/// Root of `index` in a union-find forest, compressing the path to it.
pub(super) fn find(parent: &mut [usize], index: usize) -> usize {
    let mut root = index;
    while parent[root] != root {
        root = parent[root];
    }
    let mut node = index;
    while parent[node] != root {
        let next = parent[node];
        parent[node] = root;
        node = next;
    }
    root
}
