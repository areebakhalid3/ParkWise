"""Plotly animation built only from a finished simulation result (nothing is random)."""
import plotly.graph_objects as go

from lot import SPACES, BY_ID, GATE, SECTIONS, DESTINATIONS, BUILDING

FREE, INITIAL, NEW, CAR = "#e4f0eb", "#b7c0c0", "#167a72", "#c9782b"


def build_animation(result):
    initial = set(result["initial_occupied"])
    parked = {}  # space id -> arrival number, filled in decision order

    def traces(car_xy, car_text, message):
        colors = [NEW if s.id in parked else INITIAL if s.id in initial else FREE for s in SPACES]
        total = len(initial) + len(parked)
        return [
            go.Scatter(
                x=[s.x for s in SPACES], y=[s.y for s in SPACES], mode="markers+text",
                marker=dict(symbol="square", size=21, color=colors, line=dict(color="#68757a", width=1)),
                text=[str(parked.get(s.id, "")) for s in SPACES], textfont=dict(color="#fff", size=10),
                hovertext=[s.id for s in SPACES], hoverinfo="text", showlegend=False,
            ),
            go.Scatter(
                x=[car_xy[0]], y=[car_xy[1]], mode="markers+text", text=[car_text],
                marker=dict(size=23, color=CAR, opacity=1 if car_text else 0),
                textfont=dict(color="#fff", size=10), hoverinfo="skip", showlegend=False,
            ),
            go.Scatter(
                x=[13], y=[6.3], mode="text", showlegend=False, hoverinfo="skip",
                text=[f"{message} · Occupancy {total}/{len(SPACES)} ({total / len(SPACES):.0%})"],
            ),
        ]

    start = traces(GATE, "", "Before arrivals")
    frames = [go.Frame(name="Start", data=start)]
    for d in result["decisions"]:
        car = d["car_id"]
        frames.append(go.Frame(name=f"Car {car} arriving", data=traces(GATE, str(car), f"Car {car} at the gate")))
        if d["parked"]:
            space = BY_ID[d["space"]]
            parked[space.id] = car
            frames.append(go.Frame(name=f"Car {car} parked", data=traces(
                (space.x, space.y), str(car), f"Car {car} parked in {space.id}")))
        else:
            frames.append(go.Frame(name=f"Car {car} turned away", data=traces(
                GATE, str(car), f"Car {car}: lot full, no space")))

    def args(duration):
        return dict(frame=dict(duration=duration, redraw=False), mode="immediate",
                    transition=dict(duration=int(duration * .8)))

    fig = go.Figure(data=start, frames=frames)
    for name in SECTIONS:
        xs = [s.x for s in SPACES if s.section == name]
        fig.add_annotation(x=(min(xs) + max(xs)) / 2, y=3.2, text=f"SECTION {name}", showarrow=False)
    for label, color in [("Available", FREE), ("Initially occupied", INITIAL), ("New arrival", NEW), ("Moving car", CAR)]:
        fig.add_scatter(x=[None], y=[None], mode="markers", name=label,
                        marker=dict(symbol="square", size=12, color=color, line=dict(color="#68757a", width=1)))
    fig.add_annotation(x=GATE[0], y=GATE[1] + .7, text="GATE", showarrow=False)
    for label, (x, y), color in [("WEST DOOR", DESTINATIONS["west"], "#344f61"),
                                 ("MAIN ENTRANCE", BUILDING, "#8a5a44"),
                                 ("EAST DOOR", DESTINATIONS["east"], "#344f61")]:
        fig.add_scatter(x=[x], y=[y], mode="markers+text", text=[label], textposition="bottom center",
                        marker=dict(symbol="square", size=15, color=color), hoverinfo="skip", showlegend=False)
    fig.update_layout(
        height=600, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-.32),
        xaxis=dict(visible=False, range=[-1.5, 28], fixedrange=True),
        yaxis=dict(visible=False, range=[-3.6, 7], fixedrange=True),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-.02, xanchor="left", yanchor="top", buttons=[
            dict(label="▶ Play", method="animate", args=[None, {**args(550), "fromcurrent": True}]),
            dict(label="❚❚ Pause", method="animate", args=[[None], args(0)]),
        ])],
        sliders=[dict(y=-.02, x=.25, len=.75, ticklen=0, font=dict(color="rgba(0,0,0,0)", size=1),
                      currentvalue=dict(font=dict(size=13, color="#203038")),
                      steps=[dict(label=f.name, method="animate", args=[[f.name], args(0)]) for f in frames])],
    )
    return fig
