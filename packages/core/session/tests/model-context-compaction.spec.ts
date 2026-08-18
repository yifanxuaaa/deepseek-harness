import { describe, expect, it } from 'vitest'
import { createAssistantMessage, createUserMessage } from '@deepseek-ai/dsh-llm'
import {
  createModelContextProjection,
  sessionSurfaceReader,
  Session,
  SessionId,
} from '@deepseek-ai/dsh-session'

describe('model-context compaction deltas', () => {
  it('replaces a same-length stable prefix when compaction changes its event identity', () => {
    const session = Session.create(SessionId('model-context-compaction'))
    session.append('user/message', createUserMessage({
      content: [{ type: 'text', text: 'original' }],
      source: { kind: 'user' },
    }), { surfaceOp: 'append' })
    const projection = createModelContextProjection(sessionSurfaceReader(session))
    const before = projection.snapshot()

    session.append('assistant/message', {
      turn: 1,
      step: 0,
      message: createAssistantMessage({
        content: [{ type: 'text', text: 'compacted' }],
        source: { provider: 'mock', model: 'mock' },
      }),
    }, {
      surfaceOp: { op: 'replace', start: 0, end: 0 },
      sourceEventSeqs: [0],
    })
    session.append('step/end', { turn: 1, step: 0 })

    const delta = projection.deltaSince(before.cursor)
    expect(delta).toMatchObject({ kind: 'replace', replaceFrom: 0 })
    if (delta.kind === 'replace') {
      expect(delta.segments.flatMap(segment => segment.messages).map(message => message.content)).toEqual([
        [{ type: 'text', text: 'compacted' }],
      ])
    }
  })
})
