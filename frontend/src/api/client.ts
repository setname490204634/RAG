const API_BASE_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function messageForStatus(status: number): string {
  if (status === 400 || status === 422) return "That request could not be accepted. Check the message and try again.";
  if (status === 404) return "This conversation is no longer available.";
  if (status === 409) return "The conversation changed elsewhere. Refresh and try again.";
  if (status >= 500) return "The RAG service had a problem. Try again in a moment.";
  return `The RAG service returned an error (${status}).`;
}

async function parseResponse(response: Response): Promise<unknown> {
  const text = await response.text();
  if (!text) return null;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return text;
  }
}

export async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...init.headers },
    });
  } catch {
    throw new ApiError(`Cannot reach the RAG service at ${API_BASE_URL}. Start the backend and try again.`, 0);
  }

  const payload = await parseResponse(response);
  if (!response.ok) {
    const detail = typeof payload === "object" && payload !== null && "detail" in payload
      ? String(payload.detail)
      : messageForStatus(response.status);
    throw new ApiError(detail, response.status);
  }
  return payload as T;
}

export function getApiBaseUrl(): string {
  return API_BASE_URL;
}