# Evaluación de Disartria

**Aplicación web para la evaluación acústica del habla en disartria**, pensada para logopedas y neuropsicólogos. Graba al paciente desde el navegador y calcula medidas acústicas objetivas para cada prueba.

> El nombre del repositorio (`detectorafasia`) es histórico: la app evalúa disartria, no afasia.

## Pruebas

| Prueba | Qué mide |
|---|---|
| **TMF** | Tiempo máximo de fonación |
| **Diadococinesias** | Velocidad y regularidad de sílabas repetidas (recuento automático) |
| **Lectura del Abuelo** | Velocidad de habla en lectura de texto |
| **Palabras** | Lectura de palabras con análisis acústico y distancia espectral |
| **Prosodia** | Entonación por frase |
| **Vocales** | Formantes (LPC), espacio vocálico (VSA) y ratio de centralización de formantes (FCR) |
| **En directo** | Onda, oscilograma y espectrograma en tiempo real, con imagen congelada |
| **Resumen** | Resultados de todas las pruebas de la sesión |

También calcula medidas de calidad de voz (jitter, shimmer y HNR) y las compara con valores normativos.

**Gestión de pacientes:** historial de evaluaciones y valores normalizados para seguir la evolución entre sesiones.

## Tecnología

- **Frontend:** React + Vite + Tailwind. El análisis acústico se hace en el navegador (LPC, seguimiento de formantes, espectrograma).
- **Datos:** Supabase (tablas `patients` y `evaluations`, en `supabase/schema.sql`).
- **Despliegue:** Vercel.
- **Prototipos en Python:** `app_disartria.py` y `app_parafasias.py` (Streamlit + librosa).

## Puesta en marcha

```bash
npm install
cp .env.example .env.local   # rellena VITE_SUPABASE_URL y VITE_SUPABASE_ANON_KEY
npm run dev
```

Crea las tablas en tu proyecto de Supabase con `supabase/schema.sql`.

> **Datos clínicos:** antes de usarla con pacientes reales, configura autenticación y políticas de acceso (RLS) restringidas a usuarios autenticados, y cumple la normativa de protección de datos (RGPD).

---

## Autor

**José María Torralba Muñoz**, neuropsicólogo clínico y CEO de **Neuroinn** (Granada). Desarrollada con el feedback de logopedas clínicas.
Más proyectos en [github.com/jomatorralba](https://github.com/jomatorralba).

> Herramienta de apoyo a la evaluación clínica. Los resultados deben interpretarse por un profesional y no sustituyen una exploración logopédica completa.
