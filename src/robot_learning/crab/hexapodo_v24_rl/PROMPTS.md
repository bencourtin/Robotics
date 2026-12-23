# Prompts para Claude Code
Abre Claude Code en tu proyecto, con esta carpeta dentro. Pega uno a la vez y revisa el resultado antes del siguiente.

## 1. Integrar
```
Lee hexapodo_v24_rl/CLAUDE.md y README.md, y después mi proyecto. Quiero usar este entorno del hexápodo v24 con mi código de entrenamiento.
Antes de editar, dime: qué simulador y algoritmo uso hoy, en qué difieren observación, acción, ejes y orden de los servos, y qué propones reutilizar de cada lado.
Espera mi visto bueno. Luego intégralo sin duplicar control.py y sin cambiar límites ni largos del robot. Al final corre probar.py y muéstrame la salida.
```

## 2. Probar en la GPU
```
Prepara un entorno virtual con requirements.txt y confirma que JAX ve mi RTX 3080 (10 GB). Corre probar.py y luego un ensayo de 5 M de pasos.
Mide pasos por segundo y memoria con 1024, 2048 y 4096 robots, y elige el mayor que deje un 15 % de memoria libre. Estima cuánto tardarían 100 M de pasos.
No cambies recompensas. Si algo falla, busca la causa antes de tocar la configuración.
```

## 3. Entrenar y comparar
```
Lanza el entrenamiento completo en segundo plano y guarda la salida y una copia de config.py junto a la política.
Al terminar, corre evaluar.py y compárala con la referencia: caídas por empuje, avance, inclinación y torque del fémur.
Es mejor solo si se cae menos con 35 y 40 N, sin perder más de 5 % de avance ni subir el torque en plano. Si no lo cumple, dilo claramente.
```

## 4. Ajustar recompensas
```
Con progreso.jsonl y la tabla de evaluar.py, identifica el principal problema de la política y qué término de recompensa lo explica.
Propón un solo cambio en config.py, con el efecto que esperas. Corre 20 M de pasos con dos semillas, compara y quédate con el cambio solo si mejora en ambas.
Anota cada experimento en experimentos.md.
```

## 5. Terreno irregular
```
Agrega terreno irregular a env.py como etapa siguiente, continuando desde la mejor política con --desde.
Usa un campo de alturas de MJX con desniveles de 0 a 20 mm que suban a medida que el robot aprende. Corrige lo que hoy supone piso plano: contacto de los pies, altura del torso y caída.
La política no debe ver el terreno, solo el crítico. Comprueba que en piso plano no empeore y evalúa con los bloques de evaluar.py.
```

## 6. Medir un servo real
```
Tengo un STS3215 y quiero reemplazar los valores estimados del simulador. Diseña un ensayo de péndulo con el servo: masas, posiciones, señales y qué registrar por el bus.
Escribe el script de captura con torque limitado y parada por teclado, y otro que ajuste kp, damping, frictionloss, armature y latencia comparando con MuJoCo.
Muéstrame el error antes y después, y actualiza robot/*.xml y AZAR solo cuando yo lo apruebe.
```
