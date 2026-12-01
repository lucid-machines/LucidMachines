export type ContactChannel = "general" | "founder";

export interface ContactPayload {
  channel: ContactChannel;
  name: string;
  email: string;
  subject: string;
  message: string;
  context?: string;
  website?: string;
}

export interface ContactHandlerOptions {
  env?: Record<string, string | undefined>;
  fetchImpl?: typeof fetch;
  clientIp?: string;
  now?: number;
}

export interface ContactHandlerResult {
  status: number;
  body: Record<string, unknown>;
  headers?: Record<string, string>;
}

interface ChannelMeta {
  label: string;
  defaultEmail: string;
  envKey: "CONTACT_RECIPIENT_GENERAL" | "CONTACT_RECIPIENT_FOUNDER";
  fromEnvKey: "RESEND_FROM_EMAIL_GENERAL" | "RESEND_FROM_EMAIL_FOUNDER";
}

const CHANNEL_ALLOWLIST: Record<ContactChannel, ChannelMeta> = {
  general: {
    label: "General & Support",
    defaultEmail: "contact@lucidmachines.co",
    envKey: "CONTACT_RECIPIENT_GENERAL",
    fromEnvKey: "RESEND_FROM_EMAIL_GENERAL",
  },
  founder: {
    label: "Founder & Research",
    defaultEmail: "founder@lucidmachines.co",
    envKey: "CONTACT_RECIPIENT_FOUNDER",
    fromEnvKey: "RESEND_FROM_EMAIL_FOUNDER",
  },
};

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const RATE_LIMIT_WINDOW_MS = 10 * 60 * 1000;
const RATE_LIMIT_MAX_REQUESTS = 5;
const rateLimitStore = new Map<string, number[]>();

export function resetRateLimitForTests(): void {
  rateLimitStore.clear();
}

export function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function sanitizeSingleLine(value: string): string {
  return value.replace(/[\r\n]+/g, " ").replace(/\s+/g, " ").trim();
}

function checkRateLimit(clientKey: string, now: number): { allowed: boolean; retryAfterSeconds: number } {
  const cutoff = now - RATE_LIMIT_WINDOW_MS;
  const existing = rateLimitStore.get(clientKey) ?? [];
  const recent = existing.filter((timestamp) => timestamp > cutoff);

  if (recent.length >= RATE_LIMIT_MAX_REQUESTS) {
    const oldest = recent[0] ?? now;
    const retryAfterSeconds = Math.max(1, Math.ceil((oldest + RATE_LIMIT_WINDOW_MS - now) / 1000));
    rateLimitStore.set(clientKey, recent);
    return { allowed: false, retryAfterSeconds };
  }

  recent.push(now);
  rateLimitStore.set(clientKey, recent);
  return { allowed: true, retryAfterSeconds: 0 };
}

function asString(value: unknown): string {
  return typeof value === "string" ? value : "";
}

export async function handleContactRequest(
  rawBody: unknown,
  options: ContactHandlerOptions = {},
): Promise<ContactHandlerResult> {
  if (!rawBody || typeof rawBody !== "object" || Array.isArray(rawBody)) {
    return {
      status: 400,
      body: { error: "Invalid request payload." },
    };
  }

  const record = rawBody as Record<string, unknown>;
  const honeypot = asString(record.website).trim();
  if (honeypot.length > 0) {
    return {
      status: 200,
      body: { ok: true },
    };
  }

  const channelRaw = asString(record.channel);
  if (channelRaw !== "general" && channelRaw !== "founder") {
    return {
      status: 400,
      body: { error: "Please choose a valid recipient channel." },
    };
  }
  const channel: ContactChannel = channelRaw;

  const name = sanitizeSingleLine(asString(record.name));
  if (name.length < 1 || name.length > 120) {
    return {
      status: 400,
      body: { error: "Please enter your name (1 to 120 characters)." },
    };
  }

  const email = sanitizeSingleLine(asString(record.email));
  if (email.length === 0 || email.length > 254 || !EMAIL_PATTERN.test(email)) {
    return {
      status: 400,
      body: { error: "Please enter a valid email address." },
    };
  }

  const subject = sanitizeSingleLine(asString(record.subject));
  if (subject.length < 2 || subject.length > 160) {
    return {
      status: 400,
      body: { error: "Please enter a subject (2 to 160 characters)." },
    };
  }

  const message = asString(record.message).replace(/\r\n/g, "\n").trim();
  if (message.length < 10 || message.length > 4000) {
    return {
      status: 400,
      body: { error: "Please enter a message between 10 and 4000 characters." },
    };
  }

  const context = sanitizeSingleLine(asString(record.context));
  if (context.length > 200) {
    return {
      status: 400,
      body: { error: "Context must be 200 characters or fewer." },
    };
  }

  const now = options.now ?? Date.now();
  const clientKey = sanitizeSingleLine(options.clientIp ?? "") || "anonymous";
  const rateLimit = checkRateLimit(clientKey, now);
  if (!rateLimit.allowed) {
    return {
      status: 429,
      headers: { "Retry-After": String(rateLimit.retryAfterSeconds) },
      body: {
        error: "Too many messages sent recently. Please wait a few minutes or use the direct email link below.",
      },
    };
  }

  const env = options.env ?? {};
  const apiKey = env.RESEND_API_KEY?.trim();
  if (!apiKey) {
    return {
      status: 503,
      body: {
        error: "Direct email delivery is not configured yet. Please email the address below directly.",
      },
    };
  }

  const channelMeta = CHANNEL_ALLOWLIST[channel];
  const recipientEmail = env[channelMeta.envKey]?.trim() || channelMeta.defaultEmail;
  const fromEmail =
    env[channelMeta.fromEnvKey]?.trim() ||
    env.RESEND_FROM_EMAIL?.trim() ||
    "Lucid Machines <noreply@lucidmachines.co>";
  const fullSubject = `[Lucid Machines — ${channelMeta.label}] ${subject}`;

  const textLines = [
    `Channel: ${channelMeta.label} (${recipientEmail})`,
    ...(context ? [`Context: ${context}`] : []),
    `From: ${name}`,
    `Reply-To: ${email}`,
    "",
    message,
  ];

  const htmlMessage = escapeHtml(message).replace(/\n/g, "<br />");
  const html = [
    "<div style=\"font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; color: #271321; line-height: 1.6;\">",
    `<p style="margin: 0 0 12px;"><strong>Channel:</strong> ${escapeHtml(channelMeta.label)} (${escapeHtml(recipientEmail)})</p>`,
    ...(context
      ? [`<p style="margin: 0 0 12px;"><strong>Context:</strong> ${escapeHtml(context)}</p>`]
      : []),
    `<p style="margin: 0 0 12px;"><strong>From:</strong> ${escapeHtml(name)} &lt;${escapeHtml(email)}&gt;</p>`,
    `<p style="margin: 0 0 12px;"><strong>Subject:</strong> ${escapeHtml(subject)}</p>`,
    "<hr style=\"border: 0; border-top: 1px solid #d9cbb8; margin: 16px 0;\" />",
    `<div style="white-space: pre-wrap;">${htmlMessage}</div>`,
    "</div>",
  ].join("");

  const fetchImpl = options.fetchImpl ?? globalThis.fetch;

  let resendResponse: Response;
  try {
    resendResponse = await fetchImpl("https://api.resend.com/emails", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        from: fromEmail,
        to: [recipientEmail],
        reply_to: email,
        subject: fullSubject,
        text: textLines.join("\n"),
        html,
      }),
    });
  } catch {
    return {
      status: 502,
      body: {
        error: "Email delivery failed. Please try again or use the direct email link below.",
      },
    };
  }

  if (!resendResponse.ok) {
    return {
      status: 502,
      body: {
        error: "Email delivery failed. Please try again or use the direct email link below.",
      },
    };
  }

  let data: { id?: string } | null = null;
  try {
    data = (await resendResponse.json()) as { id?: string };
  } catch {
    data = null;
  }

  return {
    status: 200,
    body: {
      ok: true,
      id: data?.id ?? null,
      recipient: recipientEmail,
    },
  };
}

export async function POST(request: Request): Promise<Response> {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return Response.json(
      { error: "Invalid JSON request body." },
      { status: 400, headers: { "Cache-Control": "no-store" } },
    );
  }

  const forwardedFor = request.headers.get("x-forwarded-for");
  const clientIp =
    forwardedFor?.split(",")[0]?.trim() || request.headers.get("x-real-ip")?.trim() || "";

  const result = await handleContactRequest(body, {
    env: process.env,
    clientIp,
  });

  return Response.json(result.body, {
    status: result.status,
    headers: {
      "Cache-Control": "no-store",
      ...result.headers,
    },
  });
}

export async function GET(): Promise<Response> {
  return Response.json(
    { error: "Method not allowed" },
    {
      status: 405,
      headers: {
        Allow: "POST",
        "Cache-Control": "no-store",
      },
    },
  );
}
