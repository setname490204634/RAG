import { Bot, LoaderCircle, User } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Message, PipelineStage } from "../types/api";

const STAGE_LABELS: Record<string, string> = {
  received: "Message received",
  routing: "Deciding whether to search the documents",
  planning: "Planning search queries",
  retrieving: "Searching documents",
  retrieved: "Evidence collected",
  verification_routing: "Deciding whether to verify claims",
  claims_generating: "Extracting claims",
  claims_generated: "Claims extracted",
  verifying: "Verifying claims",
  claims_verified: "Claims verified",
  answer_generating: "Writing the answer",
  chatting: "Answering",
};

export function stageLabel(stage: PipelineStage): string {
  return stage.detail || STAGE_LABELS[stage.stage] || stage.stage;
}

interface Props { messages: Message[]; isLoading: boolean; isSending: boolean; stages: PipelineStage[] }

export function MessageList({ messages, isLoading, isSending, stages }: Props) {
  if (isLoading) return <div className="message-list centered-state"><LoaderCircle className="spin" size={24} /><span>Loading conversation...</span></div>;
  if (messages.length === 0) return <div className="message-list centered-state"><div className="empty-message-icon"><Bot size={22} /></div><h3>This conversation is ready</h3><p>Ask a question to search your knowledge base or continue naturally.</p></div>;
  const current = stages[stages.length - 1];
  const finished = stages.slice(0, -1).slice(-4);
  return (
    <div className="message-list">
      {messages.map((message) => (
        <article className={`message-row ${message.role}`} key={message.id}>
          <div className="message-avatar">{message.role === "user" ? <User size={16} /> : <Bot size={17} />}</div>
          <div className="message-content">
            <span className="message-author">{message.role === "user" ? "You" : message.role === "system" ? "System" : "Assistant"}</span>
            <div className="message-bubble">{message.role === "assistant" ? <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown> : <p>{message.content}</p>}</div>
          </div>
        </article>
      ))}
      {isSending && (
        <article className="message-row assistant">
          <div className="message-avatar"><Bot size={17} /></div>
          <div className="message-content">
            <span className="message-author">Assistant</span>
            <div className="message-bubble">
              {finished.length > 0 && <ul className="stage-history">{finished.map((stage, index) => <li key={`${stage.stage}-${index}`}>{stageLabel(stage)}</li>)}</ul>}
              <div className="stage-current">
                <span className="typing"><i /><i /><i /></span>
                {current && <span>{stageLabel(current)}</span>}
              </div>
            </div>
          </div>
        </article>
      )}
    </div>
  );
}
