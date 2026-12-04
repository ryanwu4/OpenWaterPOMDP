# style.jl — shared figure style for the analysis scripts (journal layout).
#
#   include(joinpath(@__DIR__, "style.jl"))
#
# Everything you might want to tune lives here: column widths, fonts, line widths, and
# each policy's name, colour, marker and line style. Figures are written to docs/figures/
# as vector PDF plus a 300 dpi PNG rendered from that PDF.
#
# Sizes. Every size here (widths, heights, fonts, lines, markers) is the printed size in
# points, at the figure's final width on the page: include the PDFs at their natural size
# (or width=\columnwidth / \textwidth, which is the same). Under the hood, GR maps one plot
# pixel to one PDF point and lines of width w to w pt, but prints a font asked for at
# size s at 1.508 s pt and a marker of size m at 1.8 m pt across (measured with
# Ghostscript's bbox device), and it takes only whole-number font sizes. So a figure is
# drawn SCALE = 1.508 times larger than printed, with lines and markers scaled to match
# (`lw`, `ms`, `figsize`), and save_figure shrinks the PDF to its printed size.
#
# Font: a TrueType font (Arial, from the system) rather than GR's built-in Helvetica. GR
# draws TrueType text as vector outlines, so the PDFs carry no fonts to embed (journals
# reject unembedded fonts) and every glyph renders; the built-in Helvetica is an
# unembedded base-14 font that drops −, →, σ and Δ. On a system without Arial, set FONT to
# "dejavu sans", which ships with GR.

ENV["GKSwstype"] = "100"     # render off-screen: no GR window pops up
using Plots, Printf

const FIGDIR = joinpath(@__DIR__, "..", "docs", "figures")

# page geometry (pt): one column and the full text width of a two-column journal (IEEE)
const COL1 = 252     # 3.5 in
const COL2 = 516     # 7.16 in

const SCALE = 1.508                       # drawn size / printed size
figsize(w, h) = round.(Int, SCALE .* (w, h))   # plot `size` for a figure printed w × h pt
lw(w) = SCALE * w                         # line width for w pt printed
ms(d) = SCALE * d / 1.8                   # marker size for d pt across, printed

# typography and marks, as printed (pt)
const FONT = "Arial"
const FS_TICK, FS_GUIDE, FS_LEGEND, FS_TITLE = 7, 8, 7, 8
const LW = lw(1.0)                        # data lines, 1 pt
const MS = ms(3.6)                        # markers, 3.6 pt across
const MSW = lw(0.5)                       # marker outlines and error bars, 0.5 pt

# Policies, in legend order. Colours are Okabe–Ito (checked for colour-vision deficiency
# with the dataviz palette validator); the baselines are greys. Identity never rests on
# colour alone: each policy also has its own marker, and the line style groups them
# (dashed = tuned baselines, solid = belief-based planners, dotted = full information).
const ORDER = ["baseline", "baseline_draft", "certainty_equivalent", "pomcpow", "oracle", "compensating"]
# The policies the figures show. The compensating aim is left out: the oracle matches it
# (−0.9 ± 0.3 s, docs §7) and swims the same path unless drafting, so it adds nothing but
# clutter. Add "compensating" back here to show it everywhere.
const SHOWN = ["baseline", "baseline_draft", "certainty_equivalent", "pomcpow", "oracle"]
const NAMES = Dict("baseline" => "Sight every N", "baseline_draft" => "Sight every N + draft",
                   "certainty_equivalent" => "Certainty equivalent", "pomcpow" => "POMCPOW",
                   "oracle" => "Oracle (DPW)", "compensating" => "Compensating aim")
const COLORS = Dict("baseline" => colorant"#8C8C8C", "baseline_draft" => colorant"#000000",
                    "certainty_equivalent" => colorant"#009E73", "pomcpow" => colorant"#D55E00",
                    "oracle" => colorant"#0072B2", "compensating" => colorant"#E69F00")
const MARKERS = Dict("baseline" => :rect, "baseline_draft" => :diamond,
                     "certainty_equivalent" => :utriangle, "pomcpow" => :circle,
                     "oracle" => :dtriangle, "compensating" => :hexagon)
const STYLES = Dict("baseline" => :dash, "baseline_draft" => :dash,
                    "certainty_equivalent" => :solid, "pomcpow" => :solid,
                    "oracle" => :dot, "compensating" => :dot)
const BUOY_COLOR = colorant"#F0E442"      # Okabe–Ito yellow, outlined in black

"""Keyword arguments for one policy's line and markers (error bars take the marker colour)."""
policy_style(f; lw = LW, ms = MS) =
    (label = NAMES[f], color = COLORS[f], linestyle = STYLES[f], lw = lw, marker = MARKERS[f],
     ms = ms, msc = COLORS[f], msw = MSW)

"""
Line with markers and solid error bars: Plots draws error bars in the series' line style,
so they go in their own unlabelled series first. `style` is `policy_style(f)` or similar.
"""
function errorline!(plt, x, y, err; style...)
    st = (; style...)
    scatter!(plt, x, y; yerror = err, color = st.color, marker = st.marker, ms = st.ms,
             msc = st.color, msw = MSW, label = "")
    plot!(plt, x, y; style...)
end

"""A legend-only panel (no axes): one entry per policy in `fams`, in `columns` columns."""
function legend_panel(fams = SHOWN; columns = length(fams), kw...)
    plt = plot(; framestyle = :none, legend = :top, legend_columns = columns, kw...)
    for f in fams
        plot!(plt, [NaN], [NaN]; policy_style(f)...)
    end
    return plt
end

"""Panel title: the letter (a), (b), … and an optional facet label, set flush left."""
panel_title(i, label = "") = "($(Char('a' + i - 1)))" * (isempty(label) ? "" : "  " * label)

# defaults for every figure
default(; fontfamily = FONT, tickfontsize = FS_TICK, guidefontsize = FS_GUIDE,
        legendfontsize = FS_LEGEND, titlefontsize = FS_TITLE, titlelocation = :left,
        framestyle = :axes, grid = false, tick_direction = :out, minorticks = false,
        foreground_color_legend = nothing, background_color_legend = nothing,
        linewidth = LW, markersize = MS, markerstrokewidth = MSW, dpi = 100)

"""
Write `fig` (drawn at `figsize`) to docs/figures/<name>.pdf, shrunk to its printed size,
and <name>.png, rendered from that PDF at `dpi`. Both need Ghostscript (`gs`); without
it the PDF stays at the drawn size (scale it by 1/SCALE when including it) and GR renders
the PNG.
"""
function save_figure(fig, name; dpi = 300)
    mkpath(FIGDIR)
    pdf, png = joinpath(FIGDIR, name * ".pdf"), joinpath(FIGDIR, name * ".png")
    gs = Sys.which("gs")
    if gs === nothing
        @warn "Ghostscript not found: $name.pdf is drawn $(SCALE)× its printed size"
        savefig(fig, pdf)
        savefig(plot(fig; dpi = round(Int, dpi * 100 / 72 / SCALE)), png)
    else
        w, h = round.(Int, fig.attr[:size] ./ SCALE)
        raw = tempname() * ".pdf"
        savefig(fig, raw)
        # stderr dropped: Julia's Fontconfig environment makes gs print harmless warnings
        run(pipeline(`$gs -q -dNOPAUSE -dBATCH -dSAFER -sDEVICE=pdfwrite -dCompatibilityLevel=1.4
                      -dDEVICEWIDTHPOINTS=$w -dDEVICEHEIGHTPOINTS=$h -dFIXEDMEDIA -dPDFFitPage
                      -sOutputFile=$pdf $raw`; stderr = devnull))
        # antialiased by rendering at 4× and downscaling: gs's -dGraphicsAlphaBits crashes
        # (exit 255) on some of these PDFs
        run(pipeline(`$gs -q -dNOPAUSE -dBATCH -dSAFER -sDEVICE=png16m -r$(4dpi) -dDownScaleFactor=4
                      -sOutputFile=$png $pdf`; stderr = devnull))
        rm(raw)
    end
    println("wrote ", relpath(pdf), " and ", basename(png))
end
