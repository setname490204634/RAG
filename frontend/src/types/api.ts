export type RagMode = "auto" | "on" | "off";
export type VerificationMode = "auto" | "on" | "off";
export type MessageRole = "user" | "assistant" | "system";

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count?: number;
}

export interface Source {
  id?: string;
  title?: string;
  url?: string;
  content?: string;
  score?: number;
  [key: string]: unknown;
}

export interface Claim {
  id?: string;
  content?: string;
  status?: string;
  [key: string]: unknown;
}

export interface MessageMetadata {
  sources?: Source[];
  claims?: Claim[];
  analysis_id?: string;
  verification_id?: string;
  [key: string]: unknown;
}

export interface Message {
  id: string;
  conversation_id: string;
  role: MessageRole;
  content: string;
  created_at: string;
  metadata?: MessageMetadata;
}

export interface SendMessageRequest {
  content: string;
  rag_mode: RagMode;
  verification_mode: VerificationMode;
  /** "auto" = language of the question; otherwise a code such as "cs" or "en". */
  language?: string;
  /** "all" = every document set. */
  doc_set?: string;
}

export interface PipelineStage {
  stage: string;
  detail?: string;
  created_at?: string;
  [key: string]: unknown;
}

export interface DocumentSetsResponse {
  doc_sets: { name: string; chunks: number }[];
  languages: { code: string; chunks: number }[];
}

export interface ChatResponse {
  message: Message;
  sources?: Source[];
  claims?: Claim[];
  analysis_id?: string;
  verification_id?: string;
}