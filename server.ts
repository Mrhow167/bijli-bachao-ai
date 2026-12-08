import 'dotenv/config';
import express from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const app = express();

app.use(express.json({ limit: '16mb' }));

function getGeminiClient() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new Error('GEMINI_API_KEY is not configured on the server.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function cleanBase64(dataUrlOrBase64: string): { mimeType: string; data: string } {
  const match = /^data:([^;]+);base64,(.+)$/.exec(dataUrlOrBase64);
  if (match) {
    return { mimeType: match[1], data: match[2] };
  }
  return { mimeType: 'image/jpeg', data: dataUrlOrBase64 };
}

app.get('/api/health', (_req, res) => {
  res.json({ ok: true });
});

app.post('/api/scan-meter', async (req, res) => {
  try {
    const { image, mimeType: providedMime } = req.body as {
      image?: string;
      mimeType?: string;
    };

    if (!image || typeof image !== 'string') {
      res.status(400).json({ error: 'Missing image payload.' });
      return;
    }

    const parsed = cleanBase64(image);
    const mimeType = providedMime || parsed.mimeType || 'image/jpeg';

    const ai = getGeminiClient();

    const response = await ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: {
        parts: [
          {
            inlineData: {
              mimeType,
              data: parsed.data,
            },
          },
          {
            text: `You are an expert Pakistani electricity meter OCR inspector (WAPDA / DISCO / K-Electric / Green Bidirectional Net-Meter / Time-of-Use TOD meter).
Analyze the attached meter photo carefully.
Extract the exact cumulative kWh reading displayed on the digital LCD screen.
Pay close attention to:
- Standard digital meters: usually display total kWh (e.g., 14520 or 14520.4 kWh, or display codes like 01 / 04).
- Green / Solar Net Meters or TOD (Time-of-Use) meters: may show Total Import, Peak (T1), Off-Peak (T2), or Export kWh (code 1.8.0 import, 2.8.0 export, or T1/T2 labels).
- Ignore serial numbers, model codes, or voltage/ampere ratings (like 230V, 10(60)A, 3200 imp/kWh). Only extract the actual energy consumption reading(s) in kWh.
- If the image is NOT an electricity meter or no digits are legible, set isValidMeterImage to false and explain briefly in notes.`,
          },
        ],
      },
      config: {
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            isValidMeterImage: {
              type: Type.BOOLEAN,
              description: 'True if a digital or analog electricity meter display is visible and readable.',
            },
            totalKwh: {
              type: Type.NUMBER,
              description: 'Primary cumulative import kWh reading shown on the meter display (0 if unreadable).',
            },
            peakKwh: {
              type: Type.NUMBER,
              nullable: true,
              description: 'Peak kWh reading if visible on a TOD/Green meter, otherwise null.',
            },
            offPeakKwh: {
              type: Type.NUMBER,
              nullable: true,
              description: 'Off-Peak kWh reading if visible on a TOD/Green meter, otherwise null.',
            },
            exportKwh: {
              type: Type.NUMBER,
              nullable: true,
              description: 'Solar Export kWh reading if visible on a Green Net Meter, otherwise null.',
            },
            meterTypeDetected: {
              type: Type.STRING,
              description: 'One of: standard, tod, solar_green',
            },
            confidence: {
              type: Type.STRING,
              description: 'One of: high, medium, low',
            },
            notes: {
              type: Type.STRING,
              description: 'Short clear summary of what was read on the meter display.',
            },
          },
          required: ['isValidMeterImage', 'totalKwh', 'meterTypeDetected', 'confidence', 'notes'],
        },
      },
    });

    const rawText = (response.text ?? '{}').trim();
    const data = JSON.parse(rawText);
    res.json(data);
  } catch (err) {
    console.error('Meter scan error:', err);
    const message =
      err instanceof Error ? err.message : 'Failed to scan meter image with Gemini Vision.';
    res.status(500).json({ error: message });
  }
});

app.post('/api/scan-bill', async (req, res) => {
  try {
    const { image, mimeType: providedMime } = req.body as {
      image?: string;
      mimeType?: string;
    };

    if (!image || typeof image !== 'string') {
      res.status(400).json({ error: 'Missing image payload.' });
      return;
    }

    const parsed = cleanBase64(image);
    const mimeType = providedMime || parsed.mimeType || 'image/jpeg';

    const ai = getGeminiClient();

    const response = await ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: {
        parts: [
          {
            inlineData: {
              mimeType,
              data: parsed.data,
            },
          },
          {
            text: `You are an expert Pakistani electricity paper bill OCR parser (LESCO, K-Electric, IESCO, MEPCO, FESCO, PESCO, GEPCO, QESCO, HESCO, SEPCO, TESCO).
Inspect the uploaded electricity bill image and extract:
1. DISCO Name (standardized short name: LESCO, K-Electric, IESCO, MEPCO, FESCO, PESCO, GEPCO, QESCO, HESCO, SEPCO, or TESCO).
2. 14-Digit Reference Number (for WAPDA/DISCO bills) or Consumer/Account Number (for K-Electric), stripped of spaces/hyphens where possible.
3. Consumer Name (if visible).
4. Previous Reading (kWh) and Present Reading (kWh) printed on the bill. Note: the Present Reading on last month's paper bill becomes the user's baseline previous reading for the current month! Extract both clearly.
5. Units Consumed on the bill.
6. Billing Month (e.g., "Nov 2026" or "Oct 2026").
7. Total Payable Amount in PKR.
8. Whether the bill mentions "Protected" consumer category if visible.
If the image is not a Pakistani electricity bill or is unreadable, set isValidBillImage to false and explain briefly in notes.`,
          },
        ],
      },
      config: {
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            isValidBillImage: {
              type: Type.BOOLEAN,
              description: 'True if image shows a readable electricity bill.',
            },
            disco: {
              type: Type.STRING,
              description: 'DISCO name e.g. LESCO, K-Electric, IESCO, MEPCO, FESCO, PESCO, GEPCO.',
            },
            referenceNumber: {
              type: Type.STRING,
              description: '14-digit Reference Number or Account Number without spaces.',
            },
            consumerName: {
              type: Type.STRING,
              nullable: true,
              description: 'Consumer name printed on bill, or null.',
            },
            previousReading: {
              type: Type.NUMBER,
              nullable: true,
              description: 'Previous reading printed on the bill.',
            },
            presentReading: {
              type: Type.NUMBER,
              nullable: true,
              description: 'Present/closing reading printed on the bill (used as baseline for next month).',
            },
            unitsConsumed: {
              type: Type.NUMBER,
              nullable: true,
              description: 'Total units billed.',
            },
            billingMonth: {
              type: Type.STRING,
              nullable: true,
              description: 'Billing month and year printed on the bill.',
            },
            totalPayable: {
              type: Type.NUMBER,
              nullable: true,
              description: 'Total payable bill in PKR.',
            },
            protectedCategory: {
              type: Type.BOOLEAN,
              nullable: true,
              description: 'True if bill indicates Protected slab status.',
            },
            confidence: {
              type: Type.STRING,
              description: 'One of: high, medium, low',
            },
            notes: {
              type: Type.STRING,
              description: 'Short clear summary of extracted bill details.',
            },
          },
          required: ['isValidBillImage', 'disco', 'referenceNumber', 'confidence', 'notes'],
        },
      },
    });

    const rawText = (response.text ?? '{}').trim();
    const data = JSON.parse(rawText);
    res.json(data);
  } catch (err) {
    console.error('Bill scan error:', err);
    const message =
      err instanceof Error ? err.message : 'Failed to scan paper bill with Gemini Vision.';
    res.status(500).json({ error: message });
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    app.use(express.static(path.resolve(__dirname, 'public')));
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Bijli Bachao AI server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
