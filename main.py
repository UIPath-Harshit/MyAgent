"""Data Fabric entity agent — structured CRUD + SQL fallback.

Tool hierarchy (matches uipath-langchain entity_action_tool patterns):
- query_records: structured filters/sorts/aggregates via retrieve_records_async (preferred)
- get_record: single record by ID
- create_record: insert new record (LDO only)
- update_record: partial update by ID
- delete_record: remove by ID
- execute_sql: raw SQL fallback for joins, date math, cross-entity analytics
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Optional

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field
from uipath_langchain.chat import UiPathAzureChatOpenAI


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ENTITY_NAME = "birdCaliforniaSchoolsFrpm"
ENTITY_KEY = "aa13310e-bc43-f111-8ef3-000d3a270876"
FOLDER_KEY = "a7808fd0-8ad5-448a-8cd6-a487b9537d5e"

ALL_FIELDS = [
    "CDSCode", "AcademicYear", "CountyCode", "CountyName", "DistrictCode",
    "DistrictName", "DistrictType", "SchoolCode", "SchoolName", "SchoolType",
    "EducationalOptionType", "CharterSchoolYN", "CharterSchoolNumber",
    "CharterFundingType", "IRC", "LowGrade", "HighGrade", "NSLPProvisionStatus",
    "EnrollmentK12", "FreeMealCountK12", "PercentEligibleFreeK12",
    "FRPMCountK12", "PercentEligibleFRPMK12", "EnrollmentAges517",
    "FreeMealCountAges517", "PercentEligibleFreeAges517", "FRPMCountAges517",
    "PercentEligibleFRPMAges517", "f201314CALPADSFall1CertificationStatus",
]

FILTER_OPERATORS = ["eq", "neq", "gt", "lt", "gte", "lte", "contains", "startswith", "endswith", "in", "not_in"]
AGGREGATE_FUNCTIONS = ["COUNT", "SUM", "AVG", "MIN", "MAX"]


# ---------------------------------------------------------------------------
# Input / Output / State
# ---------------------------------------------------------------------------

class GraphInput(BaseModel):
    request: str = Field(description="Natural language request about the entity")


class GraphOutput(BaseModel):
    answer: str = Field(description="Result of the entity operation")


class GraphState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages] = []
    request: str = ""
    answer: str = ""


# ---------------------------------------------------------------------------
# SDK helpers — translate structured tool args to platform SDK types
# ---------------------------------------------------------------------------

def _build_filter_group(filters: list[dict[str, Any]]) -> Any:
    if not filters:
        return None
    from uipath.platform.entities import (
        EntityQueryFilter,
        EntityQueryFilterGroup,
        LogicalOperator,
        QueryFilterOperator,
    )

    op_map = {
        "eq": QueryFilterOperator.Equals,
        "neq": QueryFilterOperator.NotEquals,
        "gt": QueryFilterOperator.GreaterThan,
        "lt": QueryFilterOperator.LessThan,
        "gte": QueryFilterOperator.GreaterThanOrEqual,
        "lte": QueryFilterOperator.LessThanOrEqual,
        "contains": QueryFilterOperator.Contains,
        "startswith": QueryFilterOperator.StartsWith,
        "endswith": QueryFilterOperator.EndsWith,
        "in": QueryFilterOperator.In,
        "not_in": QueryFilterOperator.NotIn,
    }
    query_filters = []
    for f in filters:
        op = op_map.get(f["operator"])
        if op is None:
            continue
        qf: dict[str, Any] = {"fieldName": f["field"], "operator": op}
        if op in (QueryFilterOperator.In, QueryFilterOperator.NotIn):
            val = f["value"]
            qf["valueList"] = val if isinstance(val, list) else [val]
        else:
            qf["value"] = f["value"]
        query_filters.append(EntityQueryFilter.model_validate(qf))

    return EntityQueryFilterGroup.model_validate({
        "logicalOperator": LogicalOperator.And,
        "queryFilters": query_filters,
    })


def _build_sort_options(sort_by: Optional[str], sort_desc: bool = False) -> Any:
    if not sort_by:
        return None
    from uipath.platform.entities import EntityQuerySortOption

    return [EntityQuerySortOption.model_validate({
        "fieldName": sort_by, "isDescending": sort_desc,
    })]


def _build_aggregates(aggregate: Optional[dict[str, Any]]) -> Any:
    if not aggregate:
        return None
    from uipath.platform.entities import EntityAggregate, EntityAggregateFunction

    func_map = {
        "COUNT": EntityAggregateFunction.Count,
        "SUM": EntityAggregateFunction.Sum,
        "AVG": EntityAggregateFunction.Avg,
        "MIN": EntityAggregateFunction.Min,
        "MAX": EntityAggregateFunction.Max,
    }
    func = func_map.get(aggregate["function"])
    if func is None:
        return None
    return [EntityAggregate(function=func, field=aggregate.get("field", "*"))]


def _get_entities_service():
    """Build an EntitiesService with folder routing for SQL queries."""
    from uipath.platform import UiPath
    from uipath.platform.entities._entities_service import EntitiesService

    sdk = UiPath()
    return EntitiesService(
        sdk._config,
        sdk._execution_context,
        folders_service=sdk.folders,
        folders_map={ENTITY_NAME: FOLDER_KEY},
    )


# ---------------------------------------------------------------------------
# Tools — structured CRUD (preferred) + SQL fallback
# ---------------------------------------------------------------------------

@tool
async def query_records(
    filters: Optional[list[dict[str, Any]]] = None,
    sort_by: Optional[str] = None,
    sort_desc: bool = False,
    limit: int = 20,
    selected_fields: Optional[list[str]] = None,
    aggregate: Optional[dict[str, Any]] = None,
    group_by: Optional[list[str]] = None,
) -> str:
    """Query entity records with structured filters, sorting, and aggregation.

    This is the PRIMARY read tool. Use it for single-entity lookups, filtering,
    counting, and aggregations. Prefer this over execute_sql.

    Args:
        filters: Filter conditions combined with AND. Each filter has:
            - field: field name (e.g. "CountyName", "EnrollmentK12")
            - operator: one of eq, neq, gt, lt, gte, lte, contains, startswith, endswith, in, not_in
            - value: the value to compare against (use a list for in/not_in)
        sort_by: Field name to sort results by.
        sort_desc: Sort descending (default False).
        limit: Max records to return (default 20, max 100).
        selected_fields: Fields to include in results (default: all).
        aggregate: Aggregation operation instead of returning records:
            - function: COUNT, SUM, AVG, MIN, or MAX
            - field: field to aggregate (optional for COUNT)
        group_by: Fields to group by (use with aggregate).
    """
    from uipath.platform import UiPath

    sdk = UiPath()
    try:
        filter_group = _build_filter_group(filters or [])
        sort_options = _build_sort_options(sort_by, sort_desc)
        aggregates = _build_aggregates(aggregate)

        result = await sdk.entities.retrieve_records_async(
            entity_key=ENTITY_KEY,
            filter_group=filter_group,
            sort_options=sort_options,
            aggregates=aggregates,
            group_by=group_by,
            selected_fields=selected_fields,
            limit=limit,
        )
        items = [
            r.model_dump(by_alias=True) if hasattr(r, "model_dump") else r
            for r in result.items
        ]
        return json.dumps(
            {"records": items, "total_count": getattr(result, "total_count", len(items)), "entity": ENTITY_NAME},
            default=str,
        )
    except Exception as e:
        return json.dumps({"error": str(e), "entity": ENTITY_NAME})


@tool
async def get_record(record_id: str) -> str:
    """Retrieve a single entity record by its ID.

    Args:
        record_id: The unique ID (GUID) of the record.
    """
    from uipath.platform import UiPath

    sdk = UiPath()
    try:
        record = await sdk.entities.get_record_async(ENTITY_KEY, record_id)
        return json.dumps(
            {"record": record.model_dump(by_alias=True), "entity": ENTITY_NAME},
            default=str,
        )
    except Exception as e:
        return json.dumps({"error": str(e), "entity": ENTITY_NAME})


@tool
async def create_record(fields: dict[str, Any]) -> str:
    """Create a new record. Omit system fields (Id, CreatedBy, CreateTime, UpdatedBy, UpdateTime).

    Args:
        fields: Field name -> value for the new record.
    """
    from uipath.platform import UiPath

    sdk = UiPath()
    try:
        record = await sdk.entities.insert_record_async(ENTITY_KEY, fields)
        return json.dumps(
            {"record": record.model_dump(by_alias=True), "entity": ENTITY_NAME, "action": "created"},
            default=str,
        )
    except Exception as e:
        return json.dumps({"error": str(e), "entity": ENTITY_NAME})


@tool
async def update_record(record_id: str, fields: dict[str, Any]) -> str:
    """Update fields on an existing record. Only pass changed fields.

    Args:
        record_id: The unique ID (GUID) of the record to update.
        fields: Field name -> new value for fields to change.
    """
    from uipath.platform import UiPath

    sdk = UiPath()
    try:
        record = await sdk.entities.update_record_async(ENTITY_KEY, record_id, fields)
        return json.dumps(
            {"record": record.model_dump(by_alias=True), "entity": ENTITY_NAME, "action": "updated"},
            default=str,
        )
    except Exception as e:
        return json.dumps({"error": str(e), "entity": ENTITY_NAME})


@tool
async def delete_record(record_id: str) -> str:
    """Delete a record by its ID. This is irreversible.

    Args:
        record_id: The unique ID (GUID) of the record to delete.
    """
    from uipath.platform import UiPath

    sdk = UiPath()
    try:
        await sdk.entities.delete_record_async(ENTITY_KEY, record_id)
        return json.dumps({"entity": ENTITY_NAME, "action": "deleted", "id": record_id})
    except Exception as e:
        return json.dumps({"error": str(e), "entity": ENTITY_NAME})


@tool
async def execute_sql(sql_query: str) -> str:
    """Execute a raw SQL query against Data Fabric. FALLBACK ONLY.

    Use this ONLY when query_records cannot express the operation:
    - JOINs across multiple entities
    - Date arithmetic or functions
    - Complex aggregations spanning multiple entities
    - Subqueries or UNION

    Always include a LIMIT clause (max 100). Table name = entity name.

    Args:
        sql_query: SQL SELECT query.
    """
    svc = _get_entities_service()
    try:
        records = await svc.query_entity_records_async(sql_query=sql_query)
        return json.dumps(
            {"records": records, "total_count": len(records), "sql_query": sql_query},
            default=str,
        )
    except Exception as e:
        return json.dumps({"error": str(e), "sql_query": sql_query})


# ---------------------------------------------------------------------------
# Graph definition
# ---------------------------------------------------------------------------

FIELDS_STR = ", ".join(ALL_FIELDS)

SYSTEM_PROMPT = f"""You are a data management agent for the "{ENTITY_NAME}" entity in UiPath Data Fabric.

## Available Fields
{FIELDS_STR}

## Tool Selection Guide

**Prefer structured tools over SQL. Use execute_sql only as a last resort.**

| Need | Tool | Why |
|------|------|-----|
| Filter/sort/paginate records | **query_records** | Structured filters, no SQL syntax errors |
| Count or aggregate (SUM/AVG/MIN/MAX) | **query_records** with aggregate param | Typed, validated |
| Single record by ID | **get_record** | Direct lookup |
| Create new record | **create_record** | Omit system fields |
| Update existing record | **update_record** | Pass only changed fields |
| Delete record | **delete_record** | Irreversible |
| JOINs across entities / date math / complex analytics | **execute_sql** | Fallback only |

## Examples

- "Show schools in Alameda" → query_records with filters=[{{"field":"CountyName","operator":"eq","value":"Alameda"}}]
- "Top 5 by enrollment" → query_records with sort_by="EnrollmentK12", sort_desc=True, limit=5
- "How many schools?" → query_records with aggregate={{"function":"COUNT"}}
- "Average enrollment in Los Angeles" → query_records with filters=[...], aggregate={{"function":"AVG","field":"EnrollmentK12"}}
- "Show only school name and county" → query_records with selected_fields=["SchoolName","CountyName"]

## Rules
- If the user says "confirm", "do it", or "proceed", execute the write immediately.
- Never fabricate record IDs — use query_records to find them first.
- Use execute_sql ONLY when query_records cannot handle the request.
"""

all_tools = [query_records, get_record, create_record, update_record, delete_record, execute_sql]


async def route_input(state: GraphState) -> dict[str, Any]:
    return {"messages": [HumanMessage(content=state.request)]}


async def agent_node(state: GraphState) -> dict[str, Any]:
    llm = UiPathAzureChatOpenAI(model="gpt-4.1-mini-2025-04-14")
    llm_with_tools = llm.bind_tools(all_tools)

    messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(state.messages)
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}


async def extract_answer(state: GraphState) -> dict[str, Any]:
    last_msg = state.messages[-1] if state.messages else None
    answer = last_msg.content if last_msg else "No response generated."
    return {"answer": answer}


# Build the graph
builder = StateGraph(GraphState, input=GraphInput, output=GraphOutput)

builder.add_node("route_input", route_input)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(all_tools))
builder.add_node("extract_answer", extract_answer)

builder.add_edge(START, "route_input")
builder.add_edge("route_input", "agent")
builder.add_conditional_edges(
    "agent",
    tools_condition,
    {"tools": "tools", END: "extract_answer"},
)
builder.add_edge("tools", "agent")
builder.add_edge("extract_answer", END)

graph = builder.compile()
