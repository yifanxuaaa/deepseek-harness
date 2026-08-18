import { describe, expect, it, vi } from 'vitest'
import { registerHostInspectProvider } from '../src/inspect-registration.ts'

function provider(id = 'Service') {
  return {
    manifest: {
      id,
      description: 'test provider',
      methods: [],
    },
    query: vi.fn(),
  }
}

describe('Host inspect provider registration', () => {
  it('keeps an existing process-global provider during a preset resume', () => {
    const registration = provider()
    const register = vi.fn(() => vi.fn())
    const ctx = { cordisInspect: {
      list: () => [{ platform: 'host', id: 'Service' }],
      register,
    } }

    const dispose = registerHostInspectProvider(ctx, registration)

    expect(register).not.toHaveBeenCalled()
    expect(dispose()).toBeUndefined()
  })

  it('treats the duplicate race as idempotent', () => {
    const registration = provider()
    const register = vi.fn(() => { throw new Error('Host Cordis inspect provider "Service" is already registered') })
    const ctx = { cordisInspect: {
      list: () => [],
      register,
    } }

    expect(() => registerHostInspectProvider(ctx, registration)).not.toThrow()
    expect(register).toHaveBeenCalledOnce()
  })

  it('still propagates unrelated registration failures', () => {
    const registration = provider()
    const register = vi.fn(() => { throw new Error('registry unavailable') })
    const ctx = { cordisInspect: {
      list: () => [],
      register,
    } }

    expect(() => registerHostInspectProvider(ctx, registration)).toThrow('registry unavailable')
  })
})
