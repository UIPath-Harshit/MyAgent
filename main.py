"""Data Fabric entity agent — conversational, SQL reads + entity action writes.

Conversational LangGraph agent for birdCaliforniaSchoolsFrpm entity.
Tool hierarchy:
- execute_sql: PRIMARY read tool — NL-to-SQL for all queries, filters, aggregations
- get_record: single record by ID (when ID is already known)
- create_record: insert new record (LDO only)
- update_record: partial update by ID
- delete_record: remove by ID
"""

from __future__ import annotations

import json
from typing import Annotated, Any

from langchain_core.messages import AnyMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel
from uipath_langchain.chat import UiPathAzureChatOpenAI


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ENTITY_NAME = "birdCaliforniaSchoolsFrpm"
ENTITY_KEY = "aa13310e-bc43-f111-8ef3-000d3a270876"
FOLDER_KEY = "a7808fd0-8ad5-448a-8cd6-a487b9537d5e"


# ---------------------------------------------------------------------------
# State — conversational: messages only, runtime threads history
# ---------------------------------------------------------------------------

class GraphState(BaseModel):
    messages: Annotated[list[AnyMessage], add_messages] = []


# ---------------------------------------------------------------------------
# Helpers — lazy singletons to avoid re-instantiation on every tool call
# ---------------------------------------------------------------------------

_sdk_instance = None
_entities_svc_instance = None


def _get_sdk():
    """Get or create a cached UiPath SDK instance."""
    global _sdk_instance
    if _sdk_instance is None:
        from uipath.platform import UiPath
        _sdk_instance = UiPath()
    return _sdk_instance


def _get_entities_service():
    """Get or create a cached EntitiesService with folder routing."""
    global _entities_svc_instance
    if _entities_svc_instance is None:
        from uipath.platform.entities._entities_service import EntitiesService
        sdk = _get_sdk()
        _entities_svc_instance = EntitiesService(
            sdk._config,
            sdk._execution_context,
            folders_service=sdk.folders,
            folders_map={ENTITY_NAME: FOLDER_KEY},
        )
    return _entities_svc_instance


# ---------------------------------------------------------------------------
# Tools — SQL reads + entity action writes
# ---------------------------------------------------------------------------

@tool
async def execute_sql(sql_query: str) -> str:
    """Execute a SQL query against Data Fabric entities.

    This is the PRIMARY tool for reading data. Use it for all queries:
    filtering, sorting, aggregation, counting, joins, and analytics.

    The table name is the entity name. Always include a LIMIT clause.
    Use exact field names from the schema.

    Args:
        sql_query: SQL SELECT query (e.g. "SELECT SchoolName, EnrollmentK12
            FROM birdCaliforniaSchoolsFrpm WHERE CountyName = 'Alameda' LIMIT 5")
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


@tool
async def get_record(record_id: str) -> str:
    """Retrieve a single entity record by its ID.

    Use when you already have a record ID and need its full details.

    Args:
        record_id: The unique ID (GUID) of the record.
    """
    sdk = _get_sdk()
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
    sdk = _get_sdk()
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
    sdk = _get_sdk()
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
    sdk = _get_sdk()
    try:
        await sdk.entities.delete_record_async(ENTITY_KEY, record_id)
        return json.dumps({"entity": ENTITY_NAME, "action": "deleted", "id": record_id})
    except Exception as e:
        return json.dumps({"error": str(e), "entity": ENTITY_NAME})


# ---------------------------------------------------------------------------
# Graph definition
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = f"""You are a data management agent for the "{ENTITY_NAME}" entity in UiPath Data Fabric.

## Entity Schema

**String fields:** CDSCode, AcademicYear, CountyCode, CountyName, DistrictName, DistrictType,
SchoolCode, SchoolName, SchoolType, EducationalOptionType, CharterSchoolNumber,
CharterFundingType, LowGrade, HighGrade, NSLPProvisionStatus

**Numeric fields:** DistrictCode, CharterSchoolYN, IRC, EnrollmentK12, FreeMealCountK12,
PercentEligibleFreeK12, FRPMCountK12, PercentEligibleFRPMK12, EnrollmentAges517,
FreeMealCountAges517, PercentEligibleFreeAges517, FRPMCountAges517,
PercentEligibleFRPMAges517, f201314CALPADSFall1CertificationStatus

## Tool Selection Guide

| Need | Tool |
|------|------|
| Read / filter / sort / aggregate / count / join | **execute_sql** |
| Fetch a single record when you already have its ID | **get_record** |
| Create a new record | **create_record** |
| Update an existing record | **update_record** |
| Delete a record | **delete_record** |

## SQL Rules
- Table name = "{ENTITY_NAME}".
- Always include a WHERE clause or LIMIT (required by the API).
- Queries without WHERE must include LIMIT.
- Use exact field names from the schema above.
- SELECT with 4+ columns requires a WHERE filter.

## Write Rules
- For mutations (create/update/delete), ask the user to confirm before executing.
  When the user confirms, execute immediately.
- Never fabricate record IDs — use execute_sql to find them first.
"""

all_tools = [execute_sql, get_record, create_record, update_record, delete_record]


async def agent_node(state: GraphState) -> dict[str, Any]:
    llm = UiPathAzureChatOpenAI(model="gpt-4.1-mini-2025-04-14")
    llm_with_tools = llm.bind_tools(all_tools)

    messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(state.messages)
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}


# Build the graph
builder = StateGraph(GraphState)

builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(all_tools))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")

graph = builder.compile()
