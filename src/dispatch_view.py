"""Streamlit presentation for the ambulance dispatch simulation."""
import time

import pydeck as pdk
import streamlit as st

from src.dispatch_route import DISPATCH_SECONDS, TRAVEL_SECONDS, route_for_camera, route_position


def show_dispatch(receipt, *, animate=False):
    location = receipt["location"]
    destination = [location["longitude"], location["latitude"]]
    route = route_for_camera(destination)
    incident_id = receipt["incident_id"]
    started = st.session_state.setdefault(f"dispatch_start_{incident_id}", time.monotonic())
    elapsed = time.monotonic() - started
    progress = min(1.0, max(0.0, (elapsed - DISPATCH_SECONDS) / TRAVEL_SECONDS))
    current_stage = 0 if elapsed < DISPATCH_SECONDS else 1 if progress < 1 else 2
    stages = ["Simulated departure", "Simulated travel", "Simulated arrival"]

    if animate and current_stage == 2:
        st.rerun()
    st.subheader("Ambulance dispatch pathway")
    st.caption("Demo simulation · Playback is sped up")
    st.html(f'<p role="status" aria-live="polite">Dispatch status <strong>{stages[current_stage]}</strong></p>')
    for i, column in enumerate(st.columns(3)):
        icon = "✓" if i < current_stage else "●" if i == current_stage else "○"
        column.caption(f"{icon} {stages[i]}")
    st.progress(progress, text=f"Route progress: {progress:.0%}")
    st.caption(f"Incident location: {location.get('label') or 'Camera'} ({destination[1]:.5f}, {destination[0]:.5f})")

    if route:
        with st.expander("Route summary"):
            st.write("The ambulance departs the demo station, follows Gajuwaka Road and Scindia Road, "
                     "and stops at the road access point nearest the incident camera.")
        path = route["path"]
        ambulance, traveled, remaining = route_position(path, progress)
        route_km = route["distance_m"] / 1000
        eta = round(route["duration_s"] * (1 - progress))
        minutes, seconds = divmod(eta, 60)
        distance_col, remaining_col, eta_col = st.columns(3)
        distance_col.metric("Road distance", f"{route_km:.2f} km")
        remaining_col.metric("Distance remaining", f"{route_km * (1 - progress):.2f} km")
        eta_col.metric("Estimated drive remaining", f"{minutes}m {seconds:02d}s")
        road_layers = [
            pdk.Layer("PathLayer", [{"route": points}], get_path="route",
                      get_color=color, width_min_pixels=5)
            for points, color in ((remaining, [56, 112, 223]), (traveled, [13, 156, 110]))
            if points
        ]
        markers = [
            {"point": path[0], "label": "Demo station", "color": [49, 98, 184]},
            {"point": destination, "label": "Accident camera", "color": [206, 71, 52]},
        ]
        layers = [
            *road_layers,
            pdk.Layer("PathLayer", [{"route": [path[-1], destination]}], get_path="route",
                      get_color=[156, 112, 105], width_min_pixels=2),
            pdk.Layer("ScatterplotLayer", markers, get_position="point",
                      get_fill_color="color", radius_min_pixels=7),
            pdk.Layer("ScatterplotLayer", [{"point": ambulance}], get_position="point",
                      get_fill_color=[13, 156, 110], get_line_color=[255, 255, 255],
                      stroked=True, line_width_min_pixels=3, radius_min_pixels=11),
            pdk.Layer("TextLayer", [{"point": ambulance, "label": "+"}],
                      get_position="point", get_text="label", get_color=[255, 255, 255],
                      get_size=17),
            pdk.Layer("TextLayer", markers, get_position="point", get_text="label",
                      get_size=14, get_pixel_offset=[0, -21], get_color=[22, 36, 55],
                      background=True, get_background_color=[255, 255, 255, 235],
                      background_padding=[6, 4]),
        ]
        view = pdk.data_utils.compute_view([*path, destination])
        view.zoom = min(view.zoom, 14.6)
        st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view), height=360)
        st.caption(
            "Green marker · Ambulance. The route ends at the nearest mapped road point. "
            "[© OpenStreetMap contributors](https://www.openstreetmap.org/copyright) · "
            "[OSRM routing](https://routing.openstreetmap.de/about.html)"
        )
    else:
        st.info("A road route is available for the Visakhapatnam demo camera.")
        st.map([{"lat": destination[1], "lon": destination[0]}], zoom=14)

    if st.button("Replay route", key=f"replay_{incident_id}"):
        st.session_state[f"dispatch_start_{incident_id}"] = time.monotonic()
        st.rerun()


@st.fragment(run_every=0.75)
def live_dispatch(receipt):
    show_dispatch(receipt, animate=True)
