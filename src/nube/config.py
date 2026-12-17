"""Parámetros del procesamiento, agrupados por etapa.

Los valores por defecto funcionan con videos de teléfono a 1080p. El perfil
"ligero" reduce la resolución para equipos con poca memoria o sin GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class ConfigVideo:
    """Extracción de fotogramas."""

    fps: float = 4.0               # fotogramas por segundo que se decodifican (máximo)
    lado_max: int = 1280           # lado mayor de cada fotograma
    candidatos_max: int = 600      # en videos largos se baja la frecuencia para no pasar de aquí
    nitidez_min: float = 8.0       # varianza mínima del laplaciano
    diferencia_min: float = 1.2    # diferencia media mínima con la vista anterior
    vistas_min: int = 8            # vistas necesarias para continuar
    factor_reintento: float = 3.0  # si COLMAP no cierra la vuelta, se extrae con N veces más fps


@dataclass(frozen=True)
class ConfigDensa:
    """Estéreo multivista y fusión de la nube densa."""

    lado_max: int = 800             # resolución de los mapas de profundidad
    num_fuentes: int = 4            # vistas fuente por referencia (<= MAX_FUENTES)
    num_planos: int = 128           # hipótesis de profundidad del barrido
    radio_ventana: int = 3          # ventana de (2r+1)^2 muestras
    paso_ventana: int = 2           # separación entre muestras de la ventana
    mejores_k: int = 2              # vistas promediadas en la puntuación
    confianza_min: float = 0.5      # ZNCC mínima aceptada
    vecinos_consistencia: int = 6   # vistas con las que se compara cada mapa
    umbral_px: float = 1.0          # error de reproyección admitido
    umbral_rel: float = 0.01        # diferencia relativa de profundidad admitida
    consistentes_min: int = 2       # vistas que deben confirmar cada píxel
    divisiones_voxel: int = 384     # la caja se divide en N vóxeles por lado
    vecinos_atipicos: int = 16      # vecinos para eliminar puntos aislados
    desviaciones_atipicos: float = 2.0


@dataclass(frozen=True)
class ConfigMalla:
    """Fusión TSDF y extracción de la malla."""

    resolucion: int = 256                  # vóxeles por lado de la caja
    truncamiento_voxeles: float = 4.0      # distancia truncada, en vóxeles
    peso_min: float = 2.0                  # vistas que deben observar cada vóxel
    # Filtro de consistencia más permisivo que el de la nube: la TSDF promedia el
    # ruido, pero necesita mapas de profundidad casi completos.
    umbral_px: float = 2.0
    umbral_rel: float = 0.02
    consistentes_min: int = 1
    fraccion_componente_min: float = 0.02  # piezas sueltas más pequeñas se eliminan


@dataclass(frozen=True)
class Config:
    """Configuración completa del pipeline."""

    video: ConfigVideo = field(default_factory=ConfigVideo)
    densa: ConfigDensa = field(default_factory=ConfigDensa)
    malla: ConfigMalla = field(default_factory=ConfigMalla)

    @classmethod
    def perfil(cls, nombre: str) -> Config:
        """Devuelve el perfil ``"normal"`` o ``"ligero"``."""
        base = cls()
        if nombre == "ligero":
            return replace(
                base,
                densa=replace(base.densa, lado_max=512, num_planos=96, divisiones_voxel=256),
                malla=replace(base.malla, resolucion=160),
            )
        if nombre != "normal":
            raise ValueError(f"Perfil desconocido: {nombre}")
        return base
