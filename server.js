import express from 'express';
import cors from 'cors';
import multer from 'multer';
import sharp from 'sharp';
import { GoogleGenAI, Type } from '@google/genai';

const app = express();
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 15 * 1024 * 1024 } });
app.use(cors());

const apiKey = (process.env.GEMINI_API_KEY || '').trim();
const ai = new GoogleGenAI({ apiKey });

const MODELOS = ['gemini-3.8-flash', 'gemini-3.6-flash', 'gemini-3.5-flash-lite'];

const ESQUEMA = {
  type: Type.OBJECT,
  properties: {
    dialecto_detectado: { type: Type.STRING },
    confianza_general: { type: Type.STRING },
    transcripcion_copto: { type: Type.STRING },
    traduccion_espanol: { type: Type.STRING },
    notas_paleograficas: { type: Type.STRING },
    palabras_dudosas: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          fragmento: { type: Type.STRING },
          alternativas: { type: Type.ARRAY, items: { type: Type.STRING } },
          motivo: { type: Type.STRING },
        },
        required: ['fragmento', 'alternativas', 'motivo'],
      },
    },
  },
  required: ['dialecto_detectado', 'confianza_general', 'transcripcion_copto', 'traduccion_espanol', 'notas_paleograficas', 'palabras_dudosas'],
};

app.post('/api/traducir-copto', upload.single('imagen'), async (req, res) => {
  const inicio = Date.now();
  try {
    if (!req.file) return res.status(400).json({ error: 'Falta la imagen.' });
    console.log(`[1/3] Foto recibida (${Math.round(req.file.size / 1024)} KB). Mejorando nitidez...`);

    const imgMejorada = await sharp(req.file.buffer)
      .rotate()
      .resize({ width: 1800, withoutEnlargement: false })
      .normalize()
      .sharpen({ sigma: 1.4, m1: 1.2, m2: 1.8 })
      .jpeg({ quality: 90 })
      .toBuffer();

    const instrucciones = [
      'Eres un paleógrafo y filólogo experto en lengua copta antigua.',
      `Dialecto preferido: ${req.body.dialecto || 'auto'}.`,
      'REGLAS ESTRICTAS:',
      '1. En transcripcion_copto: escribe el texto real en caracteres Unicode coptos limpios (sin códigos como [005C]). Separa páginas con "--- Página izquierda ---" y "--- Página derecha ---".',
      '2. En traduccion_espanol: TRADUCE AL ESPAÑOL CADA LÍNEA Y CADA FRASE que transcribiste, manteniendo el mismo orden y los encabezados "--- Página izquierda ---" y "--- Página derecha ---".',
      '3. PROHIBIDO resumir, usar "..." o escribir descripciones genéricas como "[Textos fragmentarios]". Traduce las palabras y oraciones reales; usa [ilegible] solo en huecos físicos donde falte tinta o papiro.',
    ].join('\n');

    let ultimoError = null;
    for (const modelo of MODELOS) {
      try {
        console.log(`[2/3] Intentando lectura completa con ${modelo}...`);
        const config = {
          responseMimeType: 'application/json',
          responseSchema: ESQUEMA,
          temperature: 0.1,
          maxOutputTokens: 8192,
        };
        if (modelo === 'gemini-3.8-flash') {
          config.thinkingConfig = { thinkingLevel: 'low' };
        }

        const resp = await ai.models.generateContent({
          model: modelo,
          contents: [{
            role: 'user',
            parts: [
              { text: instrucciones },
              { inlineData: { mimeType: 'image/jpeg', data: imgMejorada.toString('base64') } },
            ],
          }],
          config,
        });

        const segundos = ((Date.now() - inicio) / 1000).toFixed(1);
        console.log(`[3/3] Traducción completa lista con ${modelo} en ${segundos}s.`);
        return res.json(JSON.parse(resp.text));
      } catch (err) {
        ultimoError = err;
        console.warn(`Modelo ${modelo} no disponible (${err?.status || 'error'}), probando respaldo...`);
      }
    }

    throw ultimoError || new Error('Todos los modelos están temporalmente ocupados.');
  } catch (err) {
    console.error('Error en servidor:', err?.message || err);
    res.status(500).json({ error: err?.message || 'Error al analizar la imagen.' });
  }
});

app.listen(process.env.PORT || 3001, '0.0.0.0', () => console.log('Servidor copto listo en puerto 3001 (con respaldo automático)'));


