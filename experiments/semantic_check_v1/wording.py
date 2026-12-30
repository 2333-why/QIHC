"""Each pair shares its goal and differs in the quantified requirement."""

PAIRS = [
    (
        "Select as few vertices as possible in this undirected network.",
        "A link cannot have both of its ends left out.",
        "Any vertex left out must have a neighbor in the selection.",
    ),
    (
        "Minimize the number of sites you select. The links below are bidirectional.",
        "For each link, select at least one of the two sites it joins.",
        "For each site, select either that site or at least one site directly linked to it, or both.",
    ),
    (
        "We need a minimum-size set of selected stations on this network.",
        "Every connection must touch at least one selected station.",
        "Every station outside the set must be one connection away from a selected station.",
    ),
    (
        "Choose a smallest possible collection of nodes from the given graph.",
        "No two unchosen nodes may be adjacent.",
        "No unchosen node may lack a chosen neighbor.",
    ),
    (
        "Use the fewest selected junctions for this road map. Roads are undirected links.",
        "An inspector at a selected junction checks every road incident to it. All roads require inspection.",
        "An inspector at a selected junction checks that junction and each junction connected to it by one road. All junctions require inspection.",
    ),
    (
        "Find a set of vertices of minimum cardinality for the network below.",
        "Deleting the selected set must leave no links between the remaining vertices.",
        "Every vertex that remains outside the set must have a direct link to a member of the set.",
    ),
    (
        "Keep the number of selected vertices to a minimum on this graph.",
        "Every pair joined by an edge must include a selected vertex.",
        "Each vertex together with its immediate neighbors must include a selected vertex.",
    ),
    (
        "In the following network, select as few locations as you can.",
        "Two locations can both stay unselected only if there is no direct link between them.",
        "A location can stay unselected only if one or more directly linked locations are selected.",
    ),
    (
        "Choose a minimum number of points in this undirected network.",
        "For every link, one or both of the points at its ends must be chosen.",
        "Each point has to be chosen or linked directly to at least one chosen point.",
    ),
    (
        "The following vertices are connected by undirected links. Minimize how many vertices are selected.",
        "Each link needs a selected endpoint.",
        "Each unselected vertex needs a selected neighbor.",
    ),
    (
        "On this graph find a selection of vertices that is as small as possible.",
        "The vertices excluded from the selection must have no edges among themselves.",
        "Each excluded vertex must share an edge with a vertex inside the selection.",
    ),
    (
        "Select the smallest number of stations that meets this rule on the network below.",
        "A direct connection is allowed only if at least one of its two stations is selected.",
        "A station without a direct connection to a selected station has to be selected itself.",
    ),
]
