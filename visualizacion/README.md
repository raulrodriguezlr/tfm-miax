# Visualización

Visores interactivos del TFM. Cada visor es una plantilla HTML versionada y un comando que la rellena con datos reales.

## Visor 3D del grafo de lead-lag (MIAX-232)

Muestra el grafo de un trimestre de test: cada moneda es una esfera, cada flecha va de quien adelanta a quien sigue. Se pulsa una moneda para ver a quién adelanta y a quién sigue, y se filtra por categoría y por fuerza mínima.

### Generar

Requiere la caché de velas sincronizada (CLAUDE.md §11):

```bash
python -m miax.viz graph-3d --test 2025-01-01
```

- `--test`: inicio del trimestre de test (YYYY-MM-DD, UTC). Por defecto 2025-01-01.
- `--out-dir`: carpeta de salida. Por defecto `visualizacion/salida`.
- `--rebuild`: reconstruye el panel de la caché.

El grafo es el de D-54 con la poda de D-58: factor de mercado (media) ajustado en train, aristas con FDR y poda por defecto. Sale `visualizacion/salida/grafo-3d-<AAAA>T<q>.html`.

### Abrir

Doble clic en el HTML. Hace falta conexión a internet: three y 3d-force-graph se cargan desde esm.sh (versiones fijadas en la plantilla) y las tipografías desde Google Fonts (sin ellas se usan fuentes de respaldo y el visor funciona igual).

### Qué se versiona

- Sí: `grafo-3d/plantilla.html`, `img/` y este README.
- No: `salida/` (los HTML generados pesan y se regeneran con el comando).

### Mejorar el visor

1. Abrir ticket en el backlog (los visores de la Épica 11 cuelgan de MIAX-232).
2. Editar `grafo-3d/plantilla.html`. Los datos entran por el marcador `/*DATA*/null`, que debe aparecer una sola vez. El JSON tiene `fold`, `nodes` (`id`, `cat`, `out`, `inn`) y `links` (`source`, `target`, `w`, `lag`, `sign`).
3. Usar la skill `frontend-design` para cualquier cambio de interfaz.
4. La lógica de datos vive en `src/miax/viz/graph3d.py`, no en la plantilla.
