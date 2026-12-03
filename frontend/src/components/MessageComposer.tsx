import { ArrowUp, ChevronDown } from "lucide-react";
import { useRef } from "react";
import type { RagMode, VerificationMode } from "../types/api";

interface Option { value: string; label: string }

interface Props {
  value: string;
  onChange: (value: string) => void;
  onSend: (content: string) => Promise<void>;
  disabled: boolean;
  ragMode: RagMode;
  verificationMode: VerificationMode;
  onRagModeChange: (value: RagMode) => void;
  onVerificationModeChange: (value: VerificationMode) => void;
  language: string;
  languageOptions: Option[];
  onLanguageChange: (value: string) => void;
  docSet: string;
  docSetOptions: Option[];
  onDocSetChange: (value: string) => void;
}

const MODE_OPTIONS: Option[] = [
  { value: "auto", label: "Auto" },
  { value: "on", label: "On" },
  { value: "off", label: "Off" },
];

export function MessageComposer(props: Props) {
  const { value, onChange, onSend, disabled } = props;
  const inputRef = useRef<HTMLTextAreaElement>(null);
  function resize() { const element = inputRef.current; if (!element) return; element.style.height = "auto"; element.style.height = `${Math.min(element.scrollHeight, 160)}px`; }
  function submit() { const content = value.trim(); if (!content || disabled) return; void onSend(content); }
  return (
    <div className="composer-wrap">
      <div className="composer">
        <textarea ref={inputRef} value={value} rows={1} placeholder="Ask the knowledge base anything..." disabled={disabled} onChange={(event) => { onChange(event.target.value); resize(); }} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); submit(); } }} />
        <div className="composer-toolbar">
          <div className="mode-controls">
            <Select label="RAG" value={props.ragMode} options={MODE_OPTIONS} onChange={(next) => props.onRagModeChange(next as RagMode)} />
            <Select label="Verify" value={props.verificationMode} options={MODE_OPTIONS} onChange={(next) => props.onVerificationModeChange(next as VerificationMode)} />
            <Select label="Language" value={props.language} options={props.languageOptions} onChange={props.onLanguageChange} />
            {props.docSetOptions.length > 1 && <Select label="Docs" value={props.docSet} options={props.docSetOptions} onChange={props.onDocSetChange} />}
          </div>
          <button className="send-button" aria-label="Send message" disabled={disabled || !value.trim()} onClick={submit}><ArrowUp size={18} /></button>
        </div>
      </div>
      <p className="composer-hint">Enter to send <span>·</span> Shift + Enter for a new line</p>
    </div>
  );
}

function Select({ label, value, options, onChange }: { label: string; value: string; options: Option[]; onChange: (value: string) => void }) {
  return (
    <label className="mode-select">
      <span>{label}</span>
      <div>
        <select aria-label={label} value={value} onChange={(event) => onChange(event.target.value)}>
          {options.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
        </select>
        <ChevronDown size={13} />
      </div>
    </label>
  );
}
