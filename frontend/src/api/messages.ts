import { ApiError, getApiBaseUrl, request } from "./client";
import type { ChatResponse, DocumentSetsResponse, Message, PipelineStage, SendMessageRequest } from "../types/api";

export async function getMessages(conversationId: string): Promise<Message[]> {
  const payload = await request<Message[] | { messages: Message[] }>(
    `/api/conversations/${encodeURIComponent(conversationId)}/messages`,
  );
  return Array.isArray(payload) ? payload : payload.messages;
}

export async function sendMessage(conversationId: string, body: SendMessageRequest): Promise<ChatResponse> {
  return request<ChatResponse>(`/api/conversations/${encodeURIComponent(conversationId)}/messages`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export async function getDocumentSets(): Promise<DocumentSetsResponse> {
  return request<DocumentSetsResponse>("/api/document-sets");
}

/**
 * Send a message and receive pipeline progress as server-sent events.
 * `onStage` is called for every stage; the promise resolves with the final response.
 */
export async function sendMessageStream(
  conversationId: string,
  body: SendMessageRequest,
  onStage: (stage: PipelineStage) => void,
): Promise<ChatResponse> {
  let response: Response;
  try {
    response = await fetch(`${getApiBaseUrl()}/api/conversations/${encodeURIComponent(conversationId)}/messages/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError(`Cannot reach the RAG service at ${getApiBaseUrl()}. Start the backend and try again.`, 0);
  }
  if (!response.ok || !response.body) {
    if (response.status === 404) throw new ApiError("This conversation is no longer available.", 404);
    throw new ApiError("The RAG service had a problem. Try again in a moment.", response.status);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  for (;;) {
    const { value, done } = await reader.read();
    if (value) buffer += decoder.decode(value, { stream: true });
    buffer = buffer.replace(/\r\n/g, "\n");

    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      boundary = buffer.indexOf("\n\n");

      let event = "message";
      const data: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      if (data.length === 0) continue; // keep-alive comment

      const payload = JSON.parse(data.join("\n")) as unknown;
      if (event === "stage") onStage(payload as PipelineStage);
      else if (event === "message") return payload as ChatResponse;
      else if (event === "error") {
        const detail = (payload as { detail?: string }).detail ?? "The RAG service could not answer this message.";
        throw new ApiError(detail, 500);
      }
    }

    if (done) break;
  }
  throw new ApiError("The connection to the RAG service closed before the answer arrived.", 0);
}
