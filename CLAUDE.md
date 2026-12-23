# Robot cangrejo / hexápodo v24

**Antes de trabajar, lee `docs/ESTADO.md`**: qué está hecho, qué sigue y qué decidió el usuario. Actualízalo al cerrar
cada etapa: es la memoria compartida entre la PC Linux (RTX 3080, donde se entrena) y el Mac.

## Cómo trabajar
- Español neutro, con "tú" (sin voseo ni modismos argentinos), también en preguntas y documentos.
- Comentarios que expliquen la intención y la matemática; un documento por tema en `docs/`.
- Los entrenamientos van en su propia terminal visible, con log en archivo y curvas en TensorBoard.
- Comparar siempre contra la línea base (el clásico; en el v24, la marcha de referencia), con mismos terrenos y semillas.
- Un cambio a la vez. No informar resultados que no se hayan corrido.

## Reglas del v24 (`src/robot_learning/crab/hexapodo_v24_rl/`, ver su CLAUDE.md)
- Es el cuerpo definitivo. No cambiar límites ni largos, no duplicar `control.py`, ajustar solo en `config.py`.

## Git
- El repositorio es PÚBLICO: nada personal ni claves.
- En la PC Linux no usar `git add -A`: hay archivos del diseño v10 que el usuario quiere fuera de git.
