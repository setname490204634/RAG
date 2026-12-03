import { Bot, MoreHorizontal, Pencil, Plus, Trash2, X } from "lucide-react";
import { useState } from "react";
import type { Conversation } from "../types/api";

interface Props {
  conversations: Conversation[];
  selectedId: string | null;
  isOpen: boolean;
  onCreate: () => void;
  onSelect: (id: string) => void;
  onRename: (id: string, title: string) => Promise<void>;
  onDelete: (id: string) => Promise<void>;
  onClose: () => void;
}

export function ChatSidebar({ conversations, selectedId, isOpen, onCreate, onSelect, onRename, onDelete, onClose }: Props) {
  return <aside className={`sidebar ${isOpen ? "sidebar-open" : ""}`}>
    <div className="brand-row"><div className="brand-icon"><Bot size={19} /></div><div><strong>RAG Studio</strong><span>Knowledge workspace</span></div><button className="sidebar-close" aria-label="Close conversations" onClick={onClose}><X size={18} /></button></div>
    <button className="new-chat" onClick={onCreate}><Plus size={17} /> New conversation</button>
    <div className="conversation-heading"><span>Conversations</span><span className="conversation-count">{conversations.length}</span></div>
    <div className="conversation-list">{conversations.length === 0 ? <p className="sidebar-empty">No conversations yet.</p> : conversations.map((conversation) => <ConversationItem key={conversation.id} conversation={conversation} selected={conversation.id === selectedId} onSelect={onSelect} onRename={onRename} onDelete={onDelete} />)}</div>
    <div className="sidebar-footer"><span className="status-dot" /> API-backed workspace</div>
  </aside>;
}

function ConversationItem({ conversation, selected, onSelect, onRename, onDelete }: { conversation: Conversation; selected: boolean; onSelect: (id: string) => void; onRename: (id: string, title: string) => Promise<void>; onDelete: (id: string) => Promise<void> }) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(conversation.title || "Untitled conversation");
  async function saveTitle() { const next = title.trim(); if (next) await onRename(conversation.id, next); setEditing(false); setMenuOpen(false); }
  return <div className={`conversation-item ${selected ? "conversation-selected" : ""}`}>
    <button className="conversation-button" onClick={() => onSelect(conversation.id)}><span className="conversation-title">{editing ? <input autoFocus value={title} onChange={(event) => setTitle(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") void saveTitle(); if (event.key === "Escape") setEditing(false); }} onClick={(event) => event.stopPropagation()} /> : title}</span><span className="conversation-date">{formatDate(conversation.updated_at)}</span></button>
    <button className="icon-button conversation-menu-button" aria-label="Conversation actions" onClick={() => setMenuOpen((open) => !open)}><MoreHorizontal size={17} /></button>
    {menuOpen && <div className="conversation-menu"><button onClick={() => setEditing(true)}><Pencil size={14} /> Rename</button><button className="danger-action" onClick={() => void onDelete(conversation.id)}><Trash2 size={14} /> Delete</button></div>}
  </div>;
}

function formatDate(value: string): string { const date = new Date(value); return Number.isNaN(date.valueOf()) ? "" : date.toLocaleDateString(undefined, { month: "short", day: "numeric" }); }