import { request } from "./client";
import type { Conversation, Message } from "../types/api";

interface ConversationDetail extends Conversation {
  messages?: Message[];
}

interface ConversationCollection {
  conversations: Conversation[];
}

function normalizeConversations(payload: Conversation[] | ConversationCollection): Conversation[] {
  return Array.isArray(payload) ? payload : payload.conversations;
}

export async function getConversations(): Promise<Conversation[]> {
  const payload = await request<Conversation[] | ConversationCollection>("/api/conversations");
  return normalizeConversations(payload);
}

export async function createConversation(): Promise<Conversation> {
  return request<Conversation>("/api/conversations", { method: "POST", body: JSON.stringify({}) });
}

export async function getConversation(id: string): Promise<ConversationDetail> {
  return request<ConversationDetail>(`/api/conversations/${encodeURIComponent(id)}`);
}

export async function renameConversation(id: string, title: string): Promise<Conversation> {
  return request<Conversation>(`/api/conversations/${encodeURIComponent(id)}`, {
    method: "PATCH",
    body: JSON.stringify({ title }),
  });
}

export async function deleteConversation(id: string): Promise<void> {
  await request<unknown>(`/api/conversations/${encodeURIComponent(id)}`, { method: "DELETE" });
}