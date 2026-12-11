import { useEffect, useRef, useState } from "react";

export type ContactChannel = "general" | "founder";

export interface ContactPreset {
  channel: ContactChannel;
  context?: string;
  subject?: string;
}

interface ContactModalProps {
  preset: ContactPreset | null;
  onClose: () => void;
  returnFocusTo?: HTMLElement | null;
}

const CHANNEL_INFO: Record<ContactChannel, { title: string; email: string }> = {
  general: {
    title: "General & Support",
    email: "contact@lucidmachines.co",
  },
  founder: {
    title: "Founder & Research",
    email: "founder@lucidmachines.co",
  },
};

function buildMailtoHref(
  recipient: string,
  subject: string,
  message: string,
  context: string,
  name: string,
): string {
  const params = new URLSearchParams();
  if (subject.trim()) {
    params.set("subject", subject.trim());
  }
  const bodyParts: string[] = [];
  if (context.trim()) {
    bodyParts.push(`Regarding: ${context.trim()}`);
  }
  if (message.trim()) {
    bodyParts.push(message.trim());
  }
  if (name.trim()) {
    bodyParts.push(`— ${name.trim()}`);
  }
  if (bodyParts.length > 0) {
    params.set("body", bodyParts.join("\n\n"));
  }
  const query = params.toString();
  return query ? `mailto:${recipient}?${query}` : `mailto:${recipient}`;
}

export function ContactModal({ preset, onClose, returnFocusTo }: ContactModalProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const onCloseRef = useRef(onClose);
  const returnFocusRef = useRef(returnFocusTo);
  onCloseRef.current = onClose;
  returnFocusRef.current = returnFocusTo;

  const [channel, setChannel] = useState<ContactChannel>("general");
  const [context, setContext] = useState("");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [subject, setSubject] = useState("");
  const [message, setMessage] = useState("");
  const [website, setWebsite] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [sentRecipient, setSentRecipient] = useState<string | null>(null);

  useEffect(() => {
    const element = dialogRef.current;
    if (!element) return;

    const handleClose = () => {
      document.body.style.overflow = "";
      onCloseRef.current();
      returnFocusRef.current?.focus();
    };

    element.addEventListener("close", handleClose);
    return () => {
      document.body.style.overflow = "";
      element.removeEventListener("close", handleClose);
    };
  }, []);

  useEffect(() => {
    const element = dialogRef.current;
    if (!element || !preset) return;

    setChannel(preset.channel);
    setContext(preset.context ?? "");
    setSubject(preset.subject ?? "");
    setErrorMessage(null);
    setSentRecipient(null);

    if (!element.open) {
      element.showModal();
    }
    document.body.style.overflow = "hidden";
  }, [preset]);

  const activeChannel = CHANNEL_INFO[channel];
  const fallbackMailto = buildMailtoHref(activeChannel.email, subject, message, context, name);

  const closeModal = () => {
    dialogRef.current?.close();
  };

  const handleSubmit = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (submitting) return;

    setSubmitting(true);
    setErrorMessage(null);

    const endpoint =
      (import.meta.env.VITE_CONTACT_API_URL as string | undefined)?.trim() || "/api/contact";

    try {
      const response = await fetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          channel,
          name,
          email,
          subject,
          message,
          context: context || undefined,
          website,
        }),
      });

      const payload = (await response.json().catch(() => null)) as {
        ok?: boolean;
        recipient?: string;
        error?: string;
      } | null;

      if (!response.ok || !payload?.ok) {
        setErrorMessage(
          payload?.error ||
            "Could not deliver your message right now. Please try again or use your email client below.",
        );
        return;
      }

      setSentRecipient(payload.recipient || activeChannel.email);
      setMessage("");
      setWebsite("");
    } catch {
      setErrorMessage(
        "Network error while sending your message. Please try again or use your email client below.",
      );
    } finally {
      setSubmitting(false);
    }
  };

  const resetForAnother = () => {
    setSubject("");
    setMessage("");
    setWebsite("");
    setErrorMessage(null);
    setSentRecipient(null);
  };

  return (
    <dialog
      ref={dialogRef}
      className="model-dialog contact-dialog"
      aria-labelledby="contact-dialog-title"
      onClick={(event) => {
        if (event.target === event.currentTarget) closeModal();
      }}
    >
      <div className="dialog-content">
        <div className="dialog-header">
          <div className="brand" aria-hidden="true">
            <svg viewBox="0 0 48 48" fill="none" className="brand-symbol">
              <path
                d="M3 25C13 10 35 10 45 25 35 40 13 40 3 25Z"
                stroke="currentColor"
                strokeWidth="1.5"
              />
              <path
                d="m8 17-3-4m11-1-2-5m10 3V4m8 8 2-5m6 10 3-4M14 37l-2 4m12-3v6m10-7 2 4"
                stroke="currentColor"
                strokeWidth="1.2"
              />
              <ellipse cx="24" cy="25" rx="8.5" ry="10.5" fill="currentColor" />
              <ellipse cx="24" cy="25" rx="3" ry="5.5" fill="var(--symbol-center, var(--paper))" />
              <circle cx="27" cy="21" r="1.8" fill="var(--symbol-center, var(--paper))" />
            </svg>
            <span className="brand-letters">
              <strong>lucid</strong>
              <span>machines</span>
            </span>
          </div>
          <button
            type="button"
            className="dialog-close"
            aria-label="Close contact dialog"
            onClick={closeModal}
          >
            <span />
            <span />
          </button>
        </div>

        <p className="eyebrow">Direct correspondence / Resend</p>
        <h2 id="contact-dialog-title">
          Get in <em>touch</em>
        </h2>

        <div className="contact-channel-switch" role="radiogroup" aria-label="Recipient">
          {(["general", "founder"] as const).map((key) => {
            const item = CHANNEL_INFO[key];
            const active = channel === key;
            return (
              <button
                key={key}
                type="button"
                role="radio"
                aria-checked={active}
                className={`contact-channel-option${active ? " is-active" : ""}`}
                disabled={submitting}
                onClick={() => setChannel(key)}
              >
                <span className="contact-channel-title">{item.title}</span>
                <span className="contact-channel-email">{item.email}</span>
              </button>
            );
          })}
        </div>

        {context && (
          <div className="contact-context-bar">
            <span>Regarding: {context}</span>
            <button
              type="button"
              className="contact-context-clear"
              disabled={submitting}
              onClick={() => setContext("")}
            >
              Clear
            </button>
          </div>
        )}

        {sentRecipient ? (
          <div className="contact-success" role="status" aria-live="polite">
            <p className="eyebrow">Message sent</p>
            <p className="contact-success-title">
              Delivered to <strong>{sentRecipient}</strong>.
            </p>
            <p className="contact-success-copy">
              Replies will be sent to <strong>{email}</strong>.
            </p>
            <div className="contact-submit-row">
              <button type="button" className="light-button" onClick={resetForAnother}>
                Send another message
              </button>
              <button type="button" className="primary-button" onClick={closeModal}>
                Done
              </button>
            </div>
          </div>
        ) : (
          <form className="contact-form" onSubmit={handleSubmit}>
            <div className="contact-field-row">
              <label className="contact-field">
                <span>Name</span>
                <input
                  type="text"
                  name="name"
                  autoComplete="name"
                  required
                  maxLength={120}
                  disabled={submitting}
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  placeholder="Your name"
                />
              </label>
              <label className="contact-field">
                <span>Email</span>
                <input
                  type="email"
                  name="email"
                  autoComplete="email"
                  required
                  maxLength={254}
                  disabled={submitting}
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  placeholder="you@domain.com"
                />
              </label>
            </div>

            <label className="contact-field">
              <span>Subject</span>
              <input
                type="text"
                name="subject"
                required
                minLength={2}
                maxLength={160}
                disabled={submitting}
                value={subject}
                onChange={(event) => setSubject(event.target.value)}
                placeholder="What is this regarding?"
              />
            </label>

            <label className="contact-field">
              <span className="contact-field-label-row">
                <span>Message</span>
                <span className="contact-char-count">{message.length} / 4000</span>
              </span>
              <textarea
                name="message"
                rows={5}
                required
                minLength={10}
                maxLength={4000}
                disabled={submitting}
                value={message}
                onChange={(event) => setMessage(event.target.value)}
                placeholder="Write your note, question, or research inquiry..."
              />
            </label>

            <div className="contact-honeypot" aria-hidden="true">
              <label>
                Website
                <input
                  type="text"
                  name="website"
                  tabIndex={-1}
                  autoComplete="off"
                  value={website}
                  onChange={(event) => setWebsite(event.target.value)}
                />
              </label>
            </div>

            {errorMessage && (
              <div className="contact-status contact-status-error" role="alert" aria-live="polite">
                <p>{errorMessage}</p>
                <a href={fallbackMailto}>Open pre-filled email to {activeChannel.email}</a>
              </div>
            )}

            <div className="contact-submit-row">
              <button type="submit" className="primary-button" disabled={submitting}>
                {submitting ? "Sending message..." : `Send to ${activeChannel.email}`}
              </button>
            </div>
          </form>
        )}

        <p className="contact-fallback-note">
          Prefer your email client?{" "}
          <a href={fallbackMailto}>Email {activeChannel.email} directly</a>.
        </p>
      </div>
    </dialog>
  );
}
