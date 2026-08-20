# app.py
# Complete Web-Based Figma Design System & Layer Auditor Dashboard
import asyncio
import re
from typing import Any, Dict, List, Optional
import httpx
import pandas as pd
from pydantic import BaseModel, Field
import streamlit as st
from google import genai
from google.genai import types

# ==============================================================================
# 1. PAGE CONFIGURATION & THEME SETUP
# ==============================================================================
# Sets the browser tab title, favicon, and switches the UI to wide desktop mode
st.set_page_config(
    page_title="Figma AI Design System Auditor",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# 2. DATA MODELS (Pydantic Schemas)
# ==============================================================================
# Pydantic validates our data structures and enforces strict JSON output from Gemini

class NodeAuditFinding(BaseModel):
    """Holds information about a single Figma layer that failed audit checks."""
    node_id: str
    node_name: str
    node_type: str
    issues: List[str] = Field(default_factory=list)
    context_data: Dict[str, Any] = Field(default_factory=dict)

class FileAuditSummary(BaseModel):
    """Overall statistics for the entire inspected design canvas."""
    total_nodes_inspected: int = 0
    flagged_nodes: List[NodeAuditFinding] = Field(default_factory=list)
    unlinked_color_count: int = 0
    lazy_name_count: int = 0
    missing_autolayout_count: int = 0

class LayerRenameSuggestion(BaseModel):
    """Schema for each rename suggestion produced by Gemini."""
    node_id: str
    current_name: str
    suggested_semantic_name: str = Field(
        description="Recommended name in PascalCase (e.g., UserAvatarCard, PrimaryActionButton)"
    )
    rationale: str = Field(description="Explanation of why this name was chosen.")

class DesignSystemAuditReport(BaseModel):
    """Root JSON response schema returned by Gemini."""
    file_health_score: int = Field(description="Score from 0 (poor) to 100 (flawless).")
    executive_summary: str = Field(description="High-level evaluation of file consistency.")
    rename_recommendations: List[LayerRenameSuggestion]
    top_recommended_fixes: List[str] = Field(description="Key actionable bullet points for designers.")


# ==============================================================================
# 3. FIGMA REST API CLIENT
# ==============================================================================
class FigmaClient:
    """Handles communication with the cloud-based Figma REST API."""
    BASE_URL = "https://api.figma.com/v1"

    def __init__(self, token: str):
        self.token = token
        self.headers = {"X-Figma-Token": self.token}

    async def get_file_tree(self, file_key: str, depth: int = 4) -> Dict[str, Any]:
        """Fetches the JSON AST from Figma with depth-limiting to prevent memory issues."""
        params = {"depth": depth}
        async with httpx.AsyncClient(timeout=35.0) as client:
            response = await client.get(
                f"{self.BASE_URL}/files/{file_key}",
                headers=self.headers,
                params=params,
            )
            if response.status_code == 403:
                raise PermissionError("Figma Token is invalid or does not have access to this file.")
            elif response.status_code == 404:
                raise ValueError(f"Figma File Key '{file_key}' was not found.")
            
            response.raise_for_status()
            return response.json()


# ==============================================================================
# 4. AST RECURSIVE PARSER (Static Heuristic Rules)
# ==============================================================================
# Regex matching lazy default names generated automatically by Figma
LAZY_NAME_PATTERN = re.compile(
    r"^(Frame|Group|Rectangle|Vector|Ellipse|Line|Polygon|Star|Text)\s*\d*$",
    re.IGNORECASE,
)

class FigmaTreeParser:
    """Recursively traverses the AST hierarchy to detect design anti-patterns."""
    def __init__(self):
        self.summary = FileAuditSummary()

    def audit(self, figma_json_data: Dict[str, Any]) -> FileAuditSummary:
        root_document = figma_json_data.get("document", {})
        self._traverse_node(root_document)
        return self.summary

    def _traverse_node(self, node: Dict[str, Any]):
        if not node:
            return

        self.summary.total_nodes_inspected += 1
        node_id = node.get("id", "")
        node_name = node.get("name", "")
        node_type = node.get("type", "")
        children = node.get("children", [])
        issues = []

        # Check 1: Generic default layer name
        if LAZY_NAME_PATTERN.match(node_name.strip()):
            issues.append(f"Generic layer name: '{node_name}'")
            self.summary.lazy_name_count += 1

        # Check 2: Unlinked raw hex colors
        fills = node.get("fills", [])
        bound_variables = node.get("boundVariables", {})
        styles = node.get("styles", {})

        for fill in fills:
            if fill.get("type") == "SOLID" and fill.get("visible", True):
                is_linked = ("fill" in styles) or ("fills" in bound_variables)
                if not is_linked:
                    color = fill.get("color", {})
                    r = int(color.get("r", 0) * 255)
                    g = int(color.get("g", 0) * 255)
                    b = int(color.get("b", 0) * 255)
                    issues.append(f"Unlinked color (#{r:02X}{g:02X}{b:02X})")
                    self.summary.unlinked_color_count += 1
                    break

        # Check 3: Multi-child container missing Auto-Layout
        if node_type == "FRAME" and len(children) >= 2:
            layout_mode = node.get("layoutMode", "NONE")
            if layout_mode == "NONE":
                issues.append(f"Frame with {len(children)} items missing Auto-Layout")
                self.summary.missing_autolayout_count += 1

        if issues:
            self.summary.flagged_nodes.append(
                NodeAuditFinding(
                    node_id=node_id,
                    node_name=node_name,
                    node_type=node_type,
                    issues=issues,
                    context_data={
                        "child_count": len(children),
                        "child_types": [c.get("type") for c in children[:5]],
                        "characters": node.get("characters", None),
                    },
                )
            )

        # Recursively inspect every child layer
        for child in children:
            self._traverse_node(child)


# ==============================================================================
# 5. GEMINI AI STRUCTURED AUDITOR
# ==============================================================================
class GeminiAuditor:
    """Uses Gemini 2.5 Flash to recommend semantic renames and rate file health."""
    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)

    def analyze_flagged_nodes(self, flagged_nodes: List[NodeAuditFinding]) -> DesignSystemAuditReport:
        sample_nodes = [node.model_dump() for node in flagged_nodes[:12]]
        prompt = f"""
You are a Staff Design Systems Engineer auditing a Figma file. 
Analyze these flagged layers that violated design tokens or structural rules:
{sample_nodes}

Instructions:
1. Provide clean, semantic names (PascalCase) for each layer based on context and children.
2. Evaluate file hygiene and provide a health score (0-100).
3. Provide top actionable recommendations for the team.
"""
        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=DesignSystemAuditReport,
                temperature=0.2,
            ),
        )
        return response.parsed


# ==============================================================================
# 6. STREAMLIT USER INTERFACE & FLOW
# ==============================================================================
st.title("🎨 Figma Design System & Layer Auditor")
st.caption("AI-powered static analysis & semantic layer renaming for design teams.")

# --- SIDEBAR: API CREDENTIALS ---
with st.sidebar:
    st.header("🔑 Credentials")
    figma_token_input = st.text_input(
        "Figma Access Token",
        type="password",
        help="Generate in Figma: Profile -> Settings -> Security -> Personal Access Tokens"
    )
    gemini_key_input = st.text_input(
        "Google Gemini API Key",
        type="password",
        help="Generate in Google AI Studio: aistudio.google.com"
    )
    st.divider()
    st.markdown("### How to get credentials")
    st.markdown("[Get Figma Token](https://www.figma.com/developers/api#access-tokens)")
    st.markdown("[Get Gemini API Key](https://aistudio.google.com/)")

# --- MAIN INPUT PANEL ---
col_url, col_btn = st.columns([4, 1])
with col_url:
    figma_url_or_key = st.text_input(
        "Figma File URL or Key",
        placeholder="https://www.figma.com/design/aB1cD2eF3g4H5i/My-Design or aB1cD2eF3g4H5i",
        label_visibility="collapsed"
    )
with col_btn:
    run_button = st.button("🚀 Run Audit", use_container_width=True, type="primary")

def extract_file_key(user_input: str) -> str:
    """Extracts alphanumeric file key from full URL if necessary."""
    user_input = user_input.strip()
    if "/design/" in user_input:
        parts = user_input.split("/design/")[1]
        return parts.split("/")[0]
    elif "/file/" in user_input:
        parts = user_input.split("/file/")[1]
        return parts.split("/")[0]
    return user_input

# --- AUDIT EXECUTION ---
if run_button:
    if not figma_token_input or not gemini_key_input:
        st.error("Please provide both your Figma Access Token and Gemini API Key in the left sidebar.")
        st.stop()

    if not figma_url_or_key:
        st.error("Please enter a valid Figma URL or File Key.")
        st.stop()

    file_key = extract_file_key(figma_url_or_key)

    # 1. Fetch File Tree
    with st.spinner("Connecting to Figma Cloud & downloading AST..."):
        try:
            client = FigmaClient(token=figma_token_input)
            figma_data = asyncio.run(client.get_file_tree(file_key, depth=4))
            file_name = figma_data.get("name", "Untitled")
        except Exception as e:
            st.error(f"Figma API Error: {e}")
            st.stop()

    st.success(f"Successfully loaded file: **{file_name}**")

    # 2. Static Heuristic Analysis
    parser = FigmaTreeParser()
    summary = parser.audit(figma_data)

    # 3. AI Inference with Gemini
    ai_report: Optional[DesignSystemAuditReport] = None
    if summary.flagged_nodes:
        with st.spinner("Analyzing tree structure with Gemini AI..."):
            try:
                auditor = GeminiAuditor(api_key=gemini_key_input)
                ai_report = auditor.analyze_flagged_nodes(summary.flagged_nodes)
            except Exception as e:
                st.warning(f"AI Analysis could not complete: {e}")

    # --- DASHBOARD VISUALIZATION ---
    st.divider()

    # Metrics Row
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Inspected Nodes", summary.total_nodes_inspected)
    m2.metric("Lazy Names", summary.lazy_name_count)
    m3.metric("Unlinked Colors", summary.unlinked_color_count)
    m4.metric("Missing Auto-Layout", summary.missing_autolayout_count)
    
    if ai_report:
        score = ai_report.file_health_score
        m5.metric("Health Score", f"{score}/100")
    else:
        m5.metric("Flagged Issues", len(summary.flagged_nodes))

    # Health Score & AI Summary Callout
    if ai_report:
        st.subheader("📊 Executive AI Health Assessment")
        if ai_report.file_health_score >= 80:
            st.success(f"**Score: {ai_report.file_health_score}/100** — {ai_report.executive_summary}")
        elif ai_report.file_health_score >= 50:
            st.warning(f"**Score: {ai_report.file_health_score}/100** — {ai_report.executive_summary}")
        else:
            st.error(f"**Score: {ai_report.file_health_score}/100** — {ai_report.executive_summary}")

        with st.expander("🛠️ View Top Recommended Design System Fixes", expanded=True):
            for fix in ai_report.top_recommended_fixes:
                st.markdown(f"- {fix}")

    # Tabs for Data Tables
    tab_ai, tab_raw = st.tabs(["✨ AI Rename Recommendations", "🔍 All Flagged Violations"])

    with tab_ai:
        if ai_report and ai_report.rename_recommendations:
            rename_data = [
                {
                    "Node ID": r.node_id,
                    "Current Name": r.current_name,
                    "Recommended Semantic Name": r.suggested_semantic_name,
                    "Rationale": r.rationale,
                }
                for r in ai_report.rename_recommendations
            ]
            st.dataframe(pd.DataFrame(rename_data), use_container_width=True)
        else:
            st.info("No rename suggestions needed or available.")

    with tab_raw:
        if summary.flagged_nodes:
            raw_data = [
                {
                    "Node ID": f.node_id,
                    "Type": f.node_type,
                    "Current Name": f.node_name,
                    "Issues Detected": ", ".join(f.issues),
                }
                for f in summary.flagged_nodes
            ]
            st.dataframe(pd.DataFrame(raw_data), use_container_width=True)
        else:
            st.success("No static rule violations found in the inspected nodes!")

    # Markdown Export Download
    st.divider()
    report_md = f"""# Design System Audit Report: {file_name}
- **Total Nodes Inspected:** {summary.total_nodes_inspected}
- **Lazy Layer Names:** {summary.lazy_name_count}
- **Unlinked Raw Colors:** {summary.unlinked_color_count}
- **Missing Auto-Layouts:** {summary.missing_autolayout_count}
- **Health Score:** {ai_report.file_health_score if ai_report else 'N/A'}/100

## Executive Summary
{ai_report.executive_summary if ai_report else 'Static lint completed.'}

## Recommended Layer Renames
| Node ID | Current Name | Recommended Name | Rationale |
| :--- | :--- | :--- | :--- |
"""
    if ai_report:
        for r in ai_report.rename_recommendations:
            report_md += f"| `{r.node_id}` | `{r.current_name}` | **`{r.suggested_semantic_name}`** | {r.rationale} |\n"

    st.download_button(
        label="📥 Download Markdown Audit Report",
        data=report_md,
        file_name=f"figma-audit-{file_key}.md",
        mime="text/markdown",
    )