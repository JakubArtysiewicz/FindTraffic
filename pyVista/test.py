import pyvista as pv
import numpy as np
import random
import time

plotter = pv.Plotter()

# Pokój
room = pv.Box(
    bounds=(0, 1000, 0, 1000, 0, 300)
)

plotter.add_mesh(
    room,
    style="wireframe"
)

# Wszystkie punkty
points = np.empty((0, 3), dtype=np.float32)

cloud = pv.PolyData(
    np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
)

actor = plotter.add_points(
    cloud,
    point_size=15,
    render_points_as_spheres=True
)

# Widok z góry
plotter.camera.position = (500, 500, 2000)
plotter.camera.focal_point = (500, 500, 0)
plotter.camera.up = (0, 1, 0)
plotter.enable_2d_style()


plotter.show(interactive_update=True)

last_spawn = time.time()
next_spawn = random.uniform(0.2, 1.0)

while True:

    now = time.time()

    # Dodaj nowy punkt
    if now - last_spawn >= next_spawn:

        x = random.uniform(50, 950)
        y = random.uniform(50, 950)
        z = 150.0

        new_point = np.array(
            [[x, y, z]],
            dtype=np.float32
        )

        # DODAJEMY, zamiast zastępować
        points = np.vstack([
            points,
            new_point
        ])

        # Aktualizacja PyVista
        cloud.points = points

        last_spawn = now
        next_spawn = random.uniform(0.2, 1.0)

    plotter.update()
