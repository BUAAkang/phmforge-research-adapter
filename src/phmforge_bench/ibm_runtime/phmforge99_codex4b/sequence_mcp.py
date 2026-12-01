"""Add the unit of prediction to the trend tool's public description."""

from pathlib import Path
import runpy
from mcp.server.fastmcp import FastMCP

DESCRIPTION = (
    "Fit a signal slope across the ten records for the requested channel. The two annotation "
    "predictions (qualitative_condition and failure_probability_range) describe the entire "
    "ordered sequence and use all channels. They are one pair per sequence. In contrast, "
    "assess_component_health returns component predictions for individual records."
)


if __name__=="__main__":
    add=FastMCP.add_tool

    def register(server,fn,*args,**kwargs):
        if kwargs.get("name",fn.__name__)=="detect_degradation_trend":
            kwargs["description"]=DESCRIPTION
        return add(server,fn,*args,**kwargs)

    FastMCP.add_tool=register
    runpy.run_path(str(Path(__file__).with_name("repaired_mcp.py")),run_name="__main__")
