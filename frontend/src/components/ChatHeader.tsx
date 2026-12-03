import { Pencil } from "lucide-react";
import { useState } from "react";
import type { Conversation } from "../types/api";

export function ChatHeader({ conversation, onRename }: { conversation: Conversation; onRename: (id: string, title: string) => Promise<void> }) {
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(conversation.title);
  async function save() { const next = title.trim(); if (next) await onRename(conversation.id, next); setEditing(false); }
  return <header className="chat-header"><div>{editing ? <input className="title-input" autoFocus value={title} onChange={(event) => setTitle(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") void save(); if (event.key === "Escape") setEditing(false); }} /> : <h2>{conversation.title || "Untitled conversation"}</h2>}<span>{conversation.message_count ?? 0} messages</span></div><button className="icon-button" aria-label="Rename conversation" onClick={() => setEditing(true)}><Pencil size={17} /></button></header>;
}