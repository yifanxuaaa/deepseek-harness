import { describe, expect, it } from 'vitest'
import { createAssistantMessage, createUserMessage } from '@deepseek-ai/dsh-llm'
import type { AssistantMessage, UserMessage } from '@deepseek-ai/dsh-llm'
import {
  createModelContextProjection,
  selectBalancedForkSeed,
  sessionSurfaceReader,
  Session,
  SessionId,
} from '@deepseek-ai/dsh-session'

function textMessage(text: string, role: 'user'): UserMessage
function textMessage(text: string, role: 'assistant'): AssistantMessage
function textMessage(text: string, role: 'user' | 'assistant'): UserMessage | AssistantMessage {
  return role === 'user'
    ? createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'user' } })
    : createAssistantMessage({ content: [{ type: 'text', text }], source: { provider: 'mock', model: 'mock' } })
}

function completedTurn(session: Session, turn: number, prompt: string, answer: string): void {
  session.append('turn/start', { turn })
  session.append('user/message', textMessage(prompt, 'user'), { surfaceOp: 'append' })
  session.append('step/start', { turn, step: 0 })
  session.append('assistant/message', { turn, step: 0, message: textMessage(answer, 'assistant') }, { surfaceOp: 'append' })
  session.append('step/end', { turn, step: 0 })
  session.append('turn/end', { turn, reason: { kind: 'completed' } })
}

describe('model-context projection', () => {
  it('seeds only balanced turns and exposes stable completed steps from an open turn', () => {
    const session = Session.create(SessionId('model-context'))
    completedTurn(session, 1, 'first', 'answer')
    session.append('turn/start', { turn: 2 })
    session.append('user/message', textMessage('second', 'user'), { surfaceOp: 'append' })
    session.append('step/start', { turn: 2, step: 0 })
    session.append('assistant/message', {
      turn: 2, step: 0, message: textMessage('in flight', 'assistant'),
    }, { surfaceOp: 'append' })

    const seed = selectBalancedForkSeed(session.events)
    expect(seed.seed.some(event => event.type === 'turn/start' && event.data.turn === 2)).toBe(false)

    const projection = createModelContextProjection(sessionSurfaceReader(session))
    const beforeStepEnd = projection.snapshot()
    expect(beforeStepEnd.messages.map(message => message.content)).toEqual([
      [{ type: 'text', text: 'first' }],
      [{ type: 'text', text: 'answer' }],
      [{ type: 'text', text: 'second' }],
    ])
    expect(projection.inheritedAfterForkSeed().flatMap(segment => segment.messages).map(message => message.content)).toEqual([
      [{ type: 'text', text: 'second' }],
    ])

    session.append('step/end', { turn: 2, step: 0 })
    const delta = projection.deltaSince(beforeStepEnd.cursor)
    expect(delta.kind).toBe('append')
    if (delta.kind === 'append') expect(delta.segments.flatMap(segment => segment.messages)).toHaveLength(1)
  })
})
