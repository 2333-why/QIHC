"""Each row yields a 2 x 2 group on the very same numbered graph."""

FRAMES = (
    (
        "This map shows stations and the two-way links between them. {goal} as few stations as possible.",
        "Each link must have an endpoint that is {on}.",
        "Each station that is {off} must have a direct link to a station that is {on}.",
    ),
    (
        "A network has a set of sites. Keep the number of {on} sites as small as possible.",
        "The two sites at the ends of a link cannot both be {off}.",
        "No site may be {off} unless it has a neighbor that is {on}.",
    ),
    (
        "Minimize the number of {on} stations in the following undirected network.",
        "For every connection, one or both of its ends must be {on}.",
        "For every station, that station or one of its immediate neighbors must be {on}, or both.",
    ),
    (
        "A road network connects depots in pairs. {goal} the smallest possible number of depots.",
        "Every road must run to at least one {on} depot.",
        "Every {off} depot must be one road away from at least one {on} depot.",
    ),
    (
        "In this graph of branches, we want as few {on} branches as possible.",
        "No pair of neighboring branches may both be {off}.",
        "No branch may be {off} if all its neighboring branches are {off}.",
    ),
    (
        "A list of two-way connections is given below. {goal} the fewest stations you can.",
        "There must be an {on} station at one end or both ends of each connection.",
        "There must be an {on} station next to each {off} station.",
    ),
    (
        "The stations of a network are linked as shown. {goal} as few of these stations as you can.",
        "When a station is {off}, every station directly linked to it must be {on}.",
        "When a station is {off}, at least one station directly linked to it must be {on}.",
    ),
    (
        "Given the transport links below, minimize how many terminals are {on}.",
        "A link meets the requirement if one or both terminals it joins are {on}. All links must meet it.",
        "A terminal meets the requirement if it is {on} or directly linked to an {on} terminal. All terminals must meet it.",
    ),
    (
        "Find the minimum number of {on} sites needed in this undirected network.",
        "Every link needs at least one of its two sites to be {on}.",
        "Every site needs itself or at least one directly connected site to be {on}.",
    ),
    (
        "The following routes run both ways between hubs. {goal} as few hubs as possible.",
        "Each route must have an {on} hub at one end or both.",
        "Each {off} hub must have a route directly to some {on} hub.",
    ),
    (
        "We want a minimum number of {on} facilities in this network.",
        "A facility can be {off} only when none of its neighbors are {off}.",
        "A facility can be {off} only when some neighbor is {on}.",
    ),
    (
        "Consider this system of stations with bidirectional connections. Keep the count of {on} stations to a minimum.",
        "Each connection should join an {on} station to another station, which can be {on} or {off}.",
        "Each station should either be {on} itself or have a direct connection to an {on} station.",
    ),
)

STYLES = dict(
    select=dict(goal="Select", on="selected", off="unselected"),
    open=dict(goal="Open", on="open", off="closed"),
)


def request(frame, task, style):
    goal, edge, vertex = FRAMES[frame]
    words = STYLES[style]
    rule = {"MVC": edge, "MDS": vertex}[task]
    s = (goal + " " + rule).format(**words)
    return s.replace("an selected", "a selected")
