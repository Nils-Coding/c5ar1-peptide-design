#!/usr/bin/env python3
"""
C5aR1 inhibitor design — score landscape (standalone figure).

Generates an editorial, publication-style interactive scatter plot from a
Rosetta / AlphaFold `.sc` score file.

Usage:
    python plot_scores.py <score_file.sc> [output.html]
"""

import sys
import pandas as pd
import plotly.graph_objects as go


# ── palette (kept in sync with src/style.css) ─────────────────────────────────
PAPER          = "#f6f2e8"
PAPER_RAISED   = "#fbf8f0"
INK            = "#151310"
INK_SOFT       = "#3d3a33"
INK_MUTED      = "#7a766b"
RULE           = "#d9d3c3"
RULE_SOFT      = "#e8e2d1"
ACCENT         = "#b24a1a"
DATA_PRIMARY   = "#1d3a5e"   # AF-validated
DATA_SECONDARY = "#b9b3a2"   # Rosetta-only

SERIF = "'Fraunces', Georgia, serif"
SANS  = "'Inter', system-ui, sans-serif"
MONO  = "'JetBrains Mono', ui-monospace, Menlo, monospace"


# ── parse .sc file ────────────────────────────────────────────────────────────
def parse_sc_file(filepath):
    headers = None
    rows = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("SCORE:"):
                continue
            tokens = line.split()
            if tokens[1] == "total_score":
                headers = tokens[1:]
            else:
                rows.append(tokens[1:])

    if headers is None:
        raise ValueError("No header line found in score file.")

    padded = []
    for row in rows:
        if len(row) < len(headers):
            row = row + [""] * (len(headers) - len(row))
        padded.append(row[: len(headers)])

    df = pd.DataFrame(padded, columns=headers)

    for col in df.columns:
        if col == "description":
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# ── helpers ───────────────────────────────────────────────────────────────────
def _axis_title(text):
    return dict(
        text=(
            f"<span style=\"letter-spacing:0.12em;text-transform:uppercase;"
            f"font-size:10.5px;color:{INK_MUTED};font-family:{MONO}\">{text}</span>"
        ),
        standoff=14,
    )


def _axis_style(title_text):
    return dict(
        title=_axis_title(title_text),
        gridcolor=RULE_SOFT,
        gridwidth=1,
        zeroline=True,
        zerolinecolor=RULE,
        zerolinewidth=1,
        linecolor=INK,
        linewidth=1,
        tickcolor=INK,
        tickfont=dict(family=MONO, size=11, color=INK_SOFT),
        ticks="outside",
        ticklen=5,
        showspikes=True,
        spikecolor="rgba(21,19,16,0.35)",
        spikethickness=1,
        spikedash="dot",
        spikemode="across",
    )


# ── build plot ────────────────────────────────────────────────────────────────
def build_html(df, output_path):
    numeric_cols = [c for c in df.columns if c != "description" and df[c].notna().any()]
    af_cols = [
        "pae_binder", "pae_interaction", "pae_target",
        "plddt_binder", "plddt_target", "plddt_total",
        "binder_aligned_rmsd", "target_aligned_rmsd",
    ]
    has_af = df[af_cols].notna().any(axis=1)

    default_x = "dG_separated" if "dG_separated" in numeric_cols else numeric_cols[0]
    default_y = "plddt_binder" if "plddt_binder" in numeric_cols else numeric_cols[1]

    hover_text = df.apply(
        lambda r: (
            f"<b>{r.get('description', '')}</b><br>"
            f"<span style='color:{INK_MUTED}'>dG_separated</span>  "
            f"{r.get('dG_separated', float('nan')):.3f}<br>"
            f"<span style='color:{INK_MUTED}'>plddt_binder</span>   "
            f"{r.get('plddt_binder', 'N/A')}<br>"
            f"<span style='color:{INK_MUTED}'>pae_interaction</span> "
            f"{r.get('pae_interaction', 'N/A')}"
        ),
        axis=1,
    )

    col_data = {col: df[col].tolist() for col in numeric_cols}

    fig = go.Figure()

    # Trace 0 — Rosetta only
    mask_no = ~has_af
    fig.add_trace(go.Scatter(
        x=df.loc[mask_no, default_x],
        y=df.loc[mask_no, default_y],
        mode="markers",
        name="Rosetta only",
        text=hover_text[mask_no],
        hovertemplate="%{text}<extra></extra>",
        marker=dict(color=DATA_SECONDARY, size=4.5, opacity=0.55, line=dict(width=0)),
    ))

    # Trace 1 — Rosetta + AlphaFold
    mask_af = has_af
    fig.add_trace(go.Scatter(
        x=df.loc[mask_af, default_x],
        y=df.loc[mask_af, default_y],
        mode="markers",
        name="AlphaFold re-folded",
        text=hover_text[mask_af],
        hovertemplate="%{text}<extra></extra>",
        marker=dict(
            color=DATA_PRIMARY,
            size=6.5,
            opacity=0.82,
            line=dict(width=0.5, color="rgba(251,248,240,0.9)"),
        ),
    ))

    # Dropdown helpers
    def make_axis_buttons(axis, cols):
        buttons = []
        for col in cols:
            vals_no = [v if not has_af.iloc[i] else None for i, v in enumerate(col_data[col])]
            vals_af = [v if has_af.iloc[i] else None for i, v in enumerate(col_data[col])]

            if axis == "x":
                args = [{"x": [vals_no, vals_af]}, {"xaxis.title": _axis_title(col)}]
            else:
                args = [{"y": [vals_no, vals_af]}, {"yaxis.title": _axis_title(col)}]

            buttons.append(dict(label=col, method="update", args=args))
        return buttons

    x_buttons = make_axis_buttons("x", numeric_cols)
    y_buttons = make_axis_buttons("y", numeric_cols)

    fig.update_layout(
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER_RAISED,
        font=dict(family=MONO, size=11.5, color=INK_SOFT),
        title=dict(
            text=(
                f"<span style='font-family:{SERIF};font-size:26px;color:{INK};"
                f"letter-spacing:-0.015em'>Scoring landscape of "
                f"<i style='color:{ACCENT}'>C5aR1</i></span>"
            ),
            x=0.02, y=0.96,
            xanchor="left", yanchor="top",
        ),
        xaxis=_axis_style(default_x),
        yaxis=_axis_style(default_y),
        showlegend=False,
        hovermode="closest",
        hoverlabel=dict(
            bgcolor=INK,
            bordercolor=INK,
            font=dict(family=MONO, size=11.5, color="#f3ede0"),
            align="left",
        ),
        margin=dict(l=86, r=40, t=80, b=150),
        updatemenus=[
            dict(
                buttons=x_buttons,
                direction="down",
                showactive=True,
                x=0.0, y=-0.18,
                xanchor="left", yanchor="top",
                bgcolor=PAPER_RAISED,
                bordercolor=RULE,
                font=dict(color=INK, size=11, family=MONO),
                active=numeric_cols.index(default_x),
            ),
            dict(
                buttons=y_buttons,
                direction="down",
                showactive=True,
                x=0.28, y=-0.18,
                xanchor="left", yanchor="top",
                bgcolor=PAPER_RAISED,
                bordercolor=RULE,
                font=dict(color=INK, size=11, family=MONO),
                active=numeric_cols.index(default_y),
            ),
        ],
        annotations=[
            dict(
                text=(f"<span style='font-family:{MONO};font-size:10px;"
                      f"letter-spacing:0.14em;text-transform:uppercase;"
                      f"color:{INK_MUTED}'>Horizontal axis</span>"),
                x=0.0, y=-0.115, xref="paper", yref="paper", showarrow=False,
                xanchor="left",
            ),
            dict(
                text=(f"<span style='font-family:{MONO};font-size:10px;"
                      f"letter-spacing:0.14em;text-transform:uppercase;"
                      f"color:{INK_MUTED}'>Vertical axis</span>"),
                x=0.28, y=-0.115, xref="paper", yref="paper", showarrow=False,
                xanchor="left",
            ),
            # legend (manual, editorial)
            dict(
                text=(
                    f"<span style='font-family:{MONO};font-size:11px;"
                    f"color:{INK_SOFT}'>"
                    f"<span style='color:{DATA_PRIMARY}'>●</span>&nbsp; "
                    f"AlphaFold re-folded &nbsp; <span style='color:{INK_MUTED}'>"
                    f"n = {has_af.sum():,}</span>"
                    f" &nbsp;&nbsp;&nbsp; "
                    f"<span style='color:{DATA_SECONDARY}'>●</span>&nbsp; "
                    f"Rosetta only &nbsp; <span style='color:{INK_MUTED}'>"
                    f"n = {(~has_af).sum():,}</span>"
                    f"</span>"
                ),
                x=1.0, y=-0.115, xref="paper", yref="paper", showarrow=False,
                xanchor="right",
            ),
            # figure caption
            dict(
                text=(
                    f"<span style='font-family:{MONO};font-size:10px;"
                    f"letter-spacing:0.08em;text-transform:uppercase;"
                    f"color:{INK_MUTED}'>Fig.&nbsp;1 &nbsp;·&nbsp; "
                    f"n&nbsp;=&nbsp;{len(df):,} designs &nbsp;·&nbsp; "
                    f"{has_af.sum():,} re-folded in AlphaFold</span>"
                ),
                x=0.0, y=-0.24, xref="paper", yref="paper", showarrow=False,
                xanchor="left",
            ),
        ],
    )

    html_str = fig.to_html(
        full_html=True,
        include_plotlyjs="cdn",
        config=dict(
            displayModeBar=True,
            displaylogo=False,
            modeBarButtonsToRemove=[
                "lasso2d", "select2d",
                "toggleSpikelines",
                "hoverCompareCartesian", "hoverClosestCartesian",
            ],
            toImageButtonOptions=dict(
                format="svg", filename="c5ar1_score_landscape", scale=2,
            ),
        ),
    )

    # font + page styling
    style_block = f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
  html, body {{
    margin: 0;
    padding: 0;
    background: {PAPER};
    color: {INK};
    font-family: {SANS};
    -webkit-font-smoothing: antialiased;
  }}
  body > .plotly-graph-div {{
    max-width: 1240px;
    margin: 32px auto;
    padding: 24px;
    background: {PAPER_RAISED};
    border: 1px solid {RULE};
    border-radius: 2px;
    box-shadow: 0 1px 0 rgba(20,17,10,0.02), 0 12px 32px -22px rgba(20,17,10,0.18);
  }}
  .modebar {{ right: 16px !important; top: 16px !important; }}
  .modebar-btn path {{ fill: {INK_MUTED} !important; }}
  .modebar-btn:hover path {{ fill: {INK} !important; }}
  ::selection {{ background: {ACCENT}; color: {PAPER_RAISED}; }}
</style>
"""
    html_str = html_str.replace("<head>", f"<head>\n{style_block}")

    with open(output_path, "w") as f:
        f.write(html_str)

    print(f"✓ Plot saved to {output_path}")
    print(f"  {len(df):,} designs · {has_af.sum():,} with AlphaFold validation")


# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_scores.py <scores.sc> [output.html]")
        sys.exit(1)

    sc_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else "bell_scores.html"

    print(f"Parsing {sc_path} ...")
    df = parse_sc_file(sc_path)
    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")

    build_html(df, out_path)
