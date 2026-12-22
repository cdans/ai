/**
 * Agent functions that ask a person first (`needsApproval`): the call that waits, the answer that resumes it, and what
 * happens when nobody answers.
 */
import { Injectable } from '@nestjs/common';
import * as aiSdk from 'ai';
import { convertToModelMessages, generateText, readUIMessageStream, type ModelMessage, type UIMessage } from 'ai';
import * as z from 'zod';
import { AgentFunction, AiOutputError, AiTools, type AiPendingToolCall, type AiTextStream } from '../lib/index.js';
import { FakeModel, providerError, type FakeAnswer } from '../lib/testing/index.js';
import { createAi } from './support/module.js';

const ran: string[] = [];

@Injectable()
class ShopTools {
  @AgentFunction({ name: 'refund', inputSchema: z.object({ orderId: z.string() }), needsApproval: true })
  refund({ orderId }: { orderId: string }) {
    ran.push(`refund ${orderId}`);
    return { refunded: orderId };
  }

  @AgentFunction({ name: 'find-order', inputSchema: z.object({ orderId: z.string() }) })
  find({ orderId }: { orderId: string }) {
    ran.push(`find ${orderId}`);
    return { orderId };
  }

  @AgentFunction({
    name: 'create-event',
    inputSchema: z.object({ attendees: z.array(z.string()) }),
    needsApproval: async ({ attendees }: { attendees: string[] }) =>
      attendees.length > 0 && 'This sends invitations to other people.',
  })
  createEvent({ attendees }: { attendees: string[] }) {
    ran.push(`event ${attendees.length}`);
    return 'created';
  }

  @AgentFunction({
    name: 'broken-check',
    needsApproval: () => {
      throw new Error('settings are down');
    },
  })
  brokenCheck() {
    ran.push('broken-check');
    return 'done';
  }
}

const TOOLS = [ShopTools];
const refundCall = (orderId: string) => ({ name: 'refund', input: { orderId } });

async function setup(...answers: FakeAnswer[]) {
  const model = new FakeModel(answers);
  const { ai, moduleRef } = await createAi({ models: { default: model }, defaults: { retry: false } }, { providers: [ShopTools] });
  return { ai, model, moduleRef };
}

const answer = (call: AiPendingToolCall, approved: boolean, reason?: string): ModelMessage => ({
  role: 'tool',
  content: [{ type: 'tool-approval-response', approvalId: call.approvalId, approved, ...(reason && { reason }) }],
});

/** The message `useChat()` builds from a stream, going on from `message`. */
async function read(stream: AiTextStream, message?: UIMessage): Promise<UIMessage> {
  let last: UIMessage | undefined;
  for await (const update of readUIMessageStream({ stream: stream.toUIMessageStream(), ...(message && { message }) })) {
    last = update;
  }
  return last!;
}

const START: ModelMessage[] = [{ role: 'user', content: 'Refund ord_1' }];

describe('agent functions that need approval', () => {
  beforeEach(() => {
    ran.length = 0;
  });

  it('returns the call as waiting, without running it', async () => {
    const { ai, model } = await setup({ toolCalls: [refundCall('ord_1')] });
    const result = await ai.generateText({ messages: START, tools: TOOLS });

    expect(ran).toEqual([]);
    expect(model.calls).toHaveLength(1);
    expect(result.pendingApprovals).toEqual([
      { approvalId: expect.any(String), toolCallId: 'call-1', toolName: 'refund', input: { orderId: 'ord_1' } },
    ]);
  });

  it('asks only for the inputs the function names', async () => {
    const { ai } = await setup(
      { toolCalls: [{ name: 'create-event', input: { attendees: [] } }] },
      { toolCalls: [{ name: 'create-event', input: { attendees: ['bob'] } }] },
    );
    const result = await ai.generateText({ messages: START, tools: TOOLS });

    expect(ran).toEqual(['event 0']);
    expect(result.pendingApprovals).toEqual([expect.objectContaining({ input: { attendees: ['bob'] } })]);
  });

  // `ai` passes a request's reason on since 7.0.82.
  it.runIf('StreamProviderError' in aiSdk)('gives the reason the function asks with, in the result and the stream', async () => {
    const reason = 'This sends invitations to other people.';
    const call = { toolCalls: [{ name: 'create-event', input: { attendees: ['bob'] } }] };
    const { ai } = await setup(call, call);
    const result = await ai.generateText({ messages: START, tools: TOOLS });
    const message = await read(ai.streamText({ messages: START, tools: TOOLS }));

    expect(result.pendingApprovals[0]).toMatchObject({ reason });
    expect(message.parts).toContainEqual(expect.objectContaining({ approval: expect.objectContaining({ requestReason: reason }) }));
  });

  it('asks when the check itself fails', async () => {
    const { ai } = await setup({ toolCalls: [{ name: 'broken-check' }] });
    const result = await ai.generateText({ messages: START, tools: TOOLS });

    expect(ran).toEqual([]);
    expect(result.pendingApprovals).toHaveLength(1);
  });

  it('stops while a call waits, when another call of the step has run', async () => {
    const { ai, model } = await setup({
      toolCalls: [{ name: 'find-order', input: { orderId: 'ord_1' } }, refundCall('ord_1')],
    });
    const result = await ai.generateText({ messages: START, tools: TOOLS });

    expect(ran).toEqual(['find ord_1']);
    expect(model.calls).toHaveLength(1);
    expect(result.pendingApprovals).toHaveLength(1);
  });

  it('runs an approved call once, then goes on', async () => {
    const { ai, model } = await setup({ toolCalls: [refundCall('ord_1')] }, 'Refunded.');
    const first = await ai.generateText({ messages: START, tools: TOOLS });
    const second = await ai.generateText({
      messages: [...START, ...first.responseMessages, answer(first.pendingApprovals[0]!, true)],
      tools: TOOLS,
    });

    expect(ran).toEqual(['refund ord_1']);
    expect(second.text).toBe('Refunded.');
    expect(second.pendingApprovals).toEqual([]);
    expect(model.lastCall!.toolResults).toEqual([expect.objectContaining({ toolName: 'refund', output: { refunded: 'ord_1' } })]);
  });

  it('keeps the result of an approved call in the conversation of the steps after it', async () => {
    const { ai, model } = await setup(
      { toolCalls: [refundCall('ord_1')] },
      { toolCalls: [{ name: 'find-order', input: { orderId: 'ord_1' } }] },
      'Refunded.',
    );
    const first = await ai.generateText({ messages: START, tools: TOOLS });
    const second = await ai.generateText({
      messages: [...START, ...first.responseMessages, answer(first.pendingApprovals[0]!, true)],
      tools: TOOLS,
    });

    expect(ran).toEqual(['refund ord_1', 'find ord_1']);
    expect(JSON.stringify(model.lastCall!.options.prompt)).toContain('"refunded":"ord_1"');
    expect(JSON.stringify(second.responseMessages)).toContain('"refunded":"ord_1"');
  });

  it('does not run an approved call again when the model fails after it', async () => {
    const { ai, model } = await setup({ toolCalls: [refundCall('ord_1')] });
    const first = await ai.generateText({ messages: START, tools: TOOLS });
    model.reply(providerError(503), 'Refunded.');
    await expect(
      ai.generateText({
        messages: [...START, ...first.responseMessages, answer(first.pendingApprovals[0]!, true)],
        tools: TOOLS,
        retry: { attempts: 3, backoff: { delay: 0 } },
      }),
    ).rejects.toThrow();

    expect(ran).toEqual(['refund ord_1']);
  });

  it('tells the model why a call was denied', async () => {
    const { ai, model } = await setup({ toolCalls: [refundCall('ord_1')] }, 'I did not refund it.');
    const first = await ai.generateText({ messages: START, tools: TOOLS });
    await ai.generateText({
      messages: [...START, ...first.responseMessages, answer(first.pendingApprovals[0]!, false, 'Too expensive')],
      tools: TOOLS,
    });

    expect(ran).toEqual([]);
    expect(JSON.stringify(model.lastCall!.options.prompt)).toContain('Too expensive');
  });

  it('retries a stream when the model fails after a denied call', async () => {
    const { ai, model } = await setup({ toolCalls: [refundCall('ord_1')] });
    const first = await ai.generateText({ messages: START, tools: TOOLS });
    model.reply(providerError(503), 'I did not refund it.');
    const stream = ai.streamText({
      messages: [...START, ...first.responseMessages, answer(first.pendingApprovals[0]!, false)],
      tools: TOOLS,
      retry: { attempts: 2, backoff: { delay: 0 } },
    });
    const chunks: string[] = [];
    for await (const chunk of stream.toUIMessageStream()) {
      chunks.push(chunk.type);
    }

    expect((await stream.result).text).toBe('I did not refund it.');
    expect(chunks.filter((type) => type === 'tool-output-denied')).toHaveLength(1);
  });

  it('does not retry a stream when another call was approved and ran', async () => {
    const { ai, model } = await setup({ toolCalls: [refundCall('ord_1'), refundCall('ord_2')] });
    const first = await ai.generateText({ messages: START, tools: TOOLS });
    model.reply(providerError(503), 'Refunded.');
    const stream = ai.streamText({
      messages: [
        ...START,
        ...first.responseMessages,
        answer(first.pendingApprovals[0]!, false),
        answer(first.pendingApprovals[1]!, true),
      ],
      tools: TOOLS,
      retry: { attempts: 3, backoff: { delay: 0 } },
    });

    await expect(stream.result).rejects.toThrow();
    expect(ran).toEqual(['refund ord_2']);
  });

  it('counts a call as denied when the person writes something else instead', async () => {
    const { ai, model } = await setup({ toolCalls: [refundCall('ord_1')] }, 'It is sunny.');
    const first = await ai.generateText({ messages: START, tools: TOOLS });
    const second = await ai.generateText({
      messages: [...START, ...first.responseMessages, { role: 'user', content: 'How is the weather?' }],
      tools: TOOLS,
    });

    expect(ran).toEqual([]);
    expect(second.text).toBe('It is sunny.');
    expect(JSON.stringify(model.lastCall!.options.prompt)).toContain('execution-denied');
  });

  it('keeps the reason of a denial the person sent along with a new message', async () => {
    const { ai, model } = await setup({ toolCalls: [refundCall('ord_1')] }, 'It is sunny.');
    const first = await ai.generateText({ messages: START, tools: TOOLS });
    await ai.generateText({
      messages: [
        ...START,
        ...first.responseMessages,
        answer(first.pendingApprovals[0]!, false, 'Too expensive'),
        { role: 'user', content: 'How is the weather?' },
      ],
      tools: TOOLS,
    });

    expect(JSON.stringify(model.lastCall!.options.prompt)).toContain('Too expensive');
  });

  it('goes on when the person approved one of two calls, and then wrote something else', async () => {
    const { ai, model } = await setup({ toolCalls: [refundCall('ord_1'), refundCall('ord_2')] }, 'It is sunny.', 'You are welcome.');
    const first = await ai.generateText({ messages: START, tools: TOOLS });
    const messages: ModelMessage[] = [
      ...START,
      ...first.responseMessages,
      answer(first.pendingApprovals[0]!, true),
      { role: 'user', content: 'How is the weather?' },
    ];
    const second = await ai.generateText({ messages, tools: TOOLS });
    await ai.generateText({ messages: [...messages, ...second.responseMessages, { role: 'user', content: 'Thanks' }], tools: TOOLS });

    expect(ran).toEqual([]);
    expect(second.text).toBe('It is sunny.');
    expect(JSON.stringify(model.lastCall!.options.prompt)).toContain('approved the call, but its result is missing');
  });

  it('does not tell the model that an approved call did not run when only its result was lost', async () => {
    const { ai, model } = await setup({ toolCalls: [refundCall('ord_1')] });
    const first = await ai.generateText({ messages: START, tools: TOOLS });
    const messages = [...START, ...first.responseMessages, answer(first.pendingApprovals[0]!, true)];
    model.reply(providerError(503), 'ok');
    await expect(ai.generateText({ messages, tools: TOOLS })).rejects.toThrow();
    expect(ran).toEqual(['refund ord_1']);
    await ai.generateText({ messages: [...messages, { role: 'user', content: 'Hello?' }], tools: TOOLS });
    expect(JSON.stringify(model.lastCall!.options.prompt)).not.toContain('did not run');
    expect(ran).toEqual(['refund ord_1']);
  });

  it('refuses to go on with only some of the answers, before any approved call runs', async () => {
    const { ai } = await setup({ toolCalls: [refundCall('ord_1'), refundCall('ord_2')] }, 'Done.');
    const first = await ai.generateText({ messages: START, tools: TOOLS });
    expect(first.pendingApprovals).toHaveLength(2);

    await expect(
      ai.generateText({ messages: [...START, ...first.responseMessages, answer(first.pendingApprovals[0]!, true)], tools: TOOLS }),
    ).rejects.toThrow(/call-2/);
    expect(ran).toEqual([]);
  });

  it('takes the answers from several tool messages', async () => {
    const { ai } = await setup({ toolCalls: [refundCall('ord_1'), refundCall('ord_2')] }, 'Done.');
    const first = await ai.generateText({ messages: START, tools: TOOLS });
    const answers = first.pendingApprovals.map((call) => answer(call, true));
    const second = await ai.generateText({ messages: [...START, ...first.responseMessages, ...answers], tools: TOOLS });

    expect(ran).toEqual(['refund ord_1', 'refund ord_2']);
    expect(second.text).toBe('Done.');
  });

  it('keeps the provider options of tool messages that have no answers', async () => {
    const { ai, model } = await setup('Done.');
    const result = (toolCallId: string): ModelMessage => ({
      role: 'tool',
      content: [{ type: 'tool-result', toolCallId, toolName: 'find-order', output: { type: 'text', value: 'found' } }],
      providerOptions: { fake: { cache: toolCallId } },
    });
    const calls = ['call-1', 'call-2'].map((toolCallId) => ({ type: 'tool-call' as const, toolCallId, toolName: 'find-order', input: {} }));
    await ai.generateText({ messages: [...START, { role: 'assistant', content: calls }, result('call-1'), result('call-2')] });

    expect(JSON.stringify(model.lastCall!.options.prompt)).toContain('"cache":"call-1"');
  });

  it('does not run an approved call again when its answer is sent twice', async () => {
    const { ai } = await setup({ toolCalls: [refundCall('ord_1')] }, 'Refunded.', 'Refunded.');
    const first = await ai.generateText({ messages: START, tools: TOOLS });
    const approval = answer(first.pendingApprovals[0]!, true);
    const messages = [...START, ...first.responseMessages, approval];
    const second = await ai.generateText({ messages, tools: TOOLS });
    const results = second.responseMessages.filter((message) => message.role === 'tool');

    await ai.generateText({ messages: [...messages, ...results, approval], tools: TOOLS });
    await expect(
      ai.generateText({ messages: [...messages, ...second.responseMessages, approval], tools: TOOLS }),
    ).rejects.toThrow(/not open/);
    expect(ran).toEqual(['refund ord_1']);
  });

  it('refuses an approval that comes after the person wrote something else', async () => {
    const { ai } = await setup({ toolCalls: [refundCall('ord_1')] }, 'It is sunny.');
    const first = await ai.generateText({ messages: START, tools: TOOLS });

    await expect(
      ai.generateText({
        messages: [
          ...START,
          ...first.responseMessages,
          { role: 'user', content: 'How is the weather?' },
          answer(first.pendingApprovals[0]!, true),
        ],
        tools: TOOLS,
      }),
    ).rejects.toThrow(/not open/);
    expect(ran).toEqual([]);
  });

  it('streams the request, and the answer that resumes it, as useChat() reads them', async () => {
    const { ai } = await setup(
      { toolCalls: [{ name: 'create-event', input: { attendees: ['bob'] } }] },
      'Invited Bob.',
    );
    const first = ai.streamText({ messages: START, tools: TOOLS });
    const asked = await read(first);
    const { pendingApprovals, responseMessages } = await first.result;

    expect(ran).toEqual([]);
    expect(asked.parts).toContainEqual(
      expect.objectContaining({
        type: 'tool-create-event',
        state: 'approval-requested',
        approval: expect.objectContaining({ id: pendingApprovals[0]!.approvalId }),
      }),
    );

    const done = await read(
      ai.streamText({ messages: [...START, ...responseMessages, answer(pendingApprovals[0]!, true)], tools: TOOLS }),
      asked,
    );
    expect(ran).toEqual(['event 1']);
    expect(done.parts).toContainEqual(expect.objectContaining({ type: 'tool-create-event', state: 'output-available', output: 'created' }));
    expect(done.parts).toContainEqual(expect.objectContaining({ type: 'text', text: 'Invited Bob.' }));
  });

  describe('with the messages useChat() sends', () => {
    const user = (id: string, text: string): UIMessage => ({ id, role: 'user', parts: [{ type: 'text', text }] });
    /** The message with the person's answer on its request, as `addToolApprovalResponse()` leaves it. */
    const answered = (message: UIMessage, approved: boolean): UIMessage => ({
      ...message,
      parts: message.parts.map((part) =>
        'state' in part && part.state === 'approval-requested'
          ? { ...part, state: 'approval-responded', approval: { ...part.approval, approved } }
          : part,
      ) as UIMessage['parts'],
    });

    it.each([
      { approved: true, calls: ['refund ord_1'] },
      { approved: false, calls: [] },
    ])('resumes with approved: $approved, and does not repeat it in later turns', async ({ approved, calls }) => {
      const { ai } = await setup({ toolCalls: [refundCall('ord_1')] }, 'Settled.', 'You are welcome.');
      const chat = async (messages: UIMessage[], last?: UIMessage) =>
        read(ai.streamText({ messages: await convertToModelMessages(messages), tools: TOOLS }), last);

      const question = user('1', 'Refund ord_1');
      const response = answered(await chat([question]), approved);
      const settled = await chat([question, response], response);
      expect(ran).toEqual(calls);
      const thanks = await chat([question, settled, user('2', 'Thanks')]);

      expect(thanks.parts).toContainEqual(expect.objectContaining({ type: 'text', text: 'You are welcome.' }));
      expect(ran).toEqual(calls);
    });

    it('goes on when the person approved and wrote something else, also in later turns', async () => {
      const { ai } = await setup({ toolCalls: [refundCall('ord_1')] }, 'It is sunny.', 'You are welcome.');
      const chat = async (messages: UIMessage[]) => read(ai.streamText({ messages: await convertToModelMessages(messages), tools: TOOLS }));
      const history = [user('1', 'Refund ord_1')];
      history.push(answered(await chat(history), true), user('2', 'How is the weather?'));
      history.push(await chat(history), user('3', 'Thanks'));
      const last = await chat(history);
      expect(last.parts).toContainEqual(expect.objectContaining({ type: 'text', text: 'You are welcome.' }));
      expect(ran).toEqual([]);
    });

    it('goes on when the request was ignored, also in later turns', async () => {
      const { ai } = await setup({ toolCalls: [refundCall('ord_1')] }, 'It is sunny.', 'You are welcome.');
      const chat = async (messages: UIMessage[]) => read(ai.streamText({ messages: await convertToModelMessages(messages), tools: TOOLS }));

      const history = [user('1', 'Refund ord_1')];
      history.push(await chat(history), user('2', 'How is the weather?'));
      history.push(await chat(history), user('3', 'Thanks'));
      await chat(history);

      expect(ran).toEqual([]);
    });
  });

  it('says why generateObject() has no object while a call waits', async () => {
    const { ai } = await setup({ toolCalls: [refundCall('ord_1')] });
    const call = ai.generateObject({ messages: START, tools: TOOLS, schema: z.object({ ok: z.boolean() }) });

    await expect(call).rejects.toThrow(AiOutputError);
    await expect(call).rejects.toThrow(/refund.*approval/);
    expect(ran).toEqual([]);
  });

  describe('when the provider ends a tool call with `stop`', () => {
    it('stops while a call waits', async () => {
      const waiting = { toolCalls: [{ name: 'find-order', input: { orderId: 'ord_1' } }, refundCall('ord_1')], finishReason: 'stop' as const };
      const { ai, model } = await setup(waiting, waiting, waiting);
      const result = await ai.generateText({ messages: START, tools: TOOLS });
      const streamed = await ai.streamText({ messages: START, tools: TOOLS }).result;

      expect(result.pendingApprovals).toHaveLength(1);
      expect(streamed.pendingApprovals).toHaveLength(1);
      await expect(ai.generateObject({ messages: START, tools: TOOLS, schema: z.object({ ok: z.boolean() }) })).rejects.toThrow(
        /refund.*approval/,
      );
      expect(model.calls).toHaveLength(3);
    });

    it('keeps the result of an approved call in the conversation of generateObject()', async () => {
      const { ai, model } = await setup(
        { toolCalls: [refundCall('ord_1')] },
        { toolCalls: [{ name: 'find-order', input: { orderId: 'ord_1' } }], finishReason: 'stop' },
        { object: { ok: true } },
      );
      const first = await ai.generateText({ messages: START, tools: TOOLS });
      const { object } = await ai.generateObject({
        messages: [...START, ...first.responseMessages, answer(first.pendingApprovals[0]!, true)],
        tools: TOOLS,
        schema: z.object({ ok: z.boolean() }),
      });

      expect(object).toEqual({ ok: true });
      expect(ran).toEqual(['refund ord_1', 'find ord_1']);
      expect(JSON.stringify(model.lastCall!.options.prompt)).toContain('"refunded":"ord_1"');
    });
  });

  it('asks too in code that passes the tools to `ai` itself', async () => {
    const { moduleRef, model } = await setup({ toolCalls: [refundCall('ord_1')] });
    await generateText({ model, messages: START, tools: moduleRef.get(AiTools).select(TOOLS) });

    expect(ran).toEqual([]);
  });
});
