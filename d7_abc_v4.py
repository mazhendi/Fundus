"""D7 v4: feed raw encoder features to local queries, ASIM features to fusion."""

import d7_abc_v2 as v2

VERSION = "asim_no_residual_raw_query_amsp_v1"


def adaptation(variant):
    info = v2.adaptation(variant)
    info["version"] = VERSION
    if "a" in variant:
        info["skip"]["outer_residual"] = False
    if "b" in variant:
        info["upsample"]["query_source"] = "raw_encoder"
    return info


def install(net, variant):
    # Same projections, initialization and AMSP as v2. No v3 PixelBlend.
    v2.install(net, variant)
    if "a" in variant:
        for block in net.asim:
            block.outer_residual = False
