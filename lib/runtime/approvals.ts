import type { ModelMessage, ToolContent, ToolModelMessage } from 'ai';
import { AiConfigurationError } from '../errors/ai.errors.js';

/** What the model is told of a call the person never answered. */
const UNANSWERED = 'The person did not approve the call.';
/**
 * What the model is told of an approved call without a result. `ai` runs only the approved calls of the last message, so
 * it either never ran, or ran in a model call that failed afterwards.
 */
const NO_RESULT = 'The person approved the call, but its result is missing: it may or may not have run.';

/**
 * The conversation with every approval request settled. A request the person passed over, by writing something else, is
 * denied: `ai` rejects a conversation with a tool call that has no result. A conversation that ends with an open
 * request, or with an answer to a call that is no longer open, throws before any approved call runs.
 */
export function settleApprovals(messages: readonly ModelMessage[]): ModelMessage[] {
  const settled: ModelMessage[] = [];
  for (let index = 0; index < messages.length; index++) {
    const message = messages[index]!;
    settled.push(message);
    // The answers and results of a message's calls are in the tool messages right after it: ids may repeat later on.
    const replies: ToolModelMessage[] = [];
    for (let next = messages[index + 1]; next?.role === 'tool'; next = messages[index + 1]) {
      replies.push(next);
      index++;
    }
    const answers = replies.flatMap((reply) => reply.content);
    const parts = message.role === 'assistant' && typeof message.content !== 'string' ? message.content : [];
    const open = openCalls(parts, answers);
    if (index === messages.length - 1) {
      assertAnswered(parts, open, answers);
      if (answers.some((part) => part.type === 'tool-approval-response')) {
        // In one message: `ai` reads only the last one, and would miss other answers, or that an approved call already ran.
        settled.push({ ...replies.at(-1)!, content: answers });
      } else {
        settled.push(...replies);
      }
      continue;
    }
    settled.push(...replies);
    if (open.length > 0) {
      settled.push({
        role: 'tool',
        content: open.map(({ toolCallId, toolName, reason }) => ({
          type: 'tool-result',
          toolCallId,
          toolName,
          output: { type: 'execution-denied', reason: reason ?? UNANSWERED },
        })),
      });
    }
  }
  return settled;
}

/** Throws unless the answers a conversation ends with are those its last calls wait for. */
function assertAnswered(parts: AssistantParts, open: ReturnType<typeof openCalls>, answers: ToolContent): void {
  const unanswered = open.filter((call) => !call.answered);
  if (unanswered.length > 0) {
    throw new AiConfigurationError(
      'The conversation ends with tool calls that wait for approval. Add a `tool-approval-response` for each to ' +
        `\`messages\`: ${unanswered.map((call) => `${call.toolName} (${call.toolCallId})`).join(', ')}.`,
    );
  }
  const requested = new Set(parts.flatMap((part) => (part.type === 'tool-approval-request' ? [part.approvalId] : [])));
  const late = answers.flatMap((part) =>
    part.type === 'tool-approval-response' && !requested.has(part.approvalId) ? [part.approvalId] : [],
  );
  if (late.length > 0) {
    // `ai` would run an approved call again, or one the model was told was denied.
    throw new AiConfigurationError(
      `The conversation ends with answers to approval requests that are not open: ${late.join(', ')}. ` +
        'Send an answer right after the message that asks for it, and only once.',
    );
  }
}

type AssistantParts = Exclude<Extract<ModelMessage, { role: 'assistant' }>['content'], string>;

/** The calls that asked for approval and have no result. The provider settles those it runs itself. */
function openCalls(parts: AssistantParts, answers: ToolContent) {
  const finished = new Set(answers.flatMap((part) => (part.type === 'tool-result' ? [part.toolCallId] : [])));
  return parts.flatMap((request) => {
    if (request.type !== 'tool-approval-request' || finished.has(request.toolCallId)) {
      return [];
    }
    const call = parts.find((part) => part.type === 'tool-call' && part.toolCallId === request.toolCallId);
    const answer = answers.find((part) => part.type === 'tool-approval-response' && part.approvalId === request.approvalId);
    if (call?.type !== 'tool-call' || call.providerExecuted) {
      return [];
    }
    const { approved = false, reason } = answer?.type === 'tool-approval-response' ? answer : {};
    return [{ toolCallId: call.toolCallId, toolName: call.toolName, answered: answer !== undefined, reason: approved ? NO_RESULT : reason }];
  });
}
