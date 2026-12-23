import { createColumnHelper } from '@tanstack/react-table'
import { useState } from 'react'
import { useApi, type Schemas } from '@/api/client'
import { DataTable } from '@/components/DataTable'
import type { Features } from '@/components/data-table-features'
import { QueryState } from '@/components/QueryState'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { pct, price, usdt, utc } from '@/lib/format'

type Order = Schemas['OrderRow']
type Trade = Schemas['TradeRow']
type OrderStatus = Schemas['OrderStatus']
const oc = createColumnHelper<Features, Order>()
const tc = createColumnHelper<Features, Trade>()

const STATUS: Record<OrderStatus, { label: string; tone: 'ok' | 'warn' | 'danger' | 'neutral' | 'long' }> = {
  PENDING: { label: 'pending', tone: 'long' },
  FILLED: { label: 'filled', tone: 'ok' },
  PARTIAL: { label: 'partly filled', tone: 'warn' },
  BLOCKED: { label: 'blocked, no price', tone: 'danger' },
  FORCED_EXIT: { label: 'forced exit, no price', tone: 'warn' },
  MISSED: { label: 'missed, data after deadline', tone: 'neutral' },
}
const isStatus = (v: string): v is OrderStatus => v in STATUS

const orderColumns = [
  oc.accessor('row_stamp', { header: 'Candle', cell: (i) => utc(i.getValue()) }),
  oc.accessor('symbol', { header: 'Asset' }),
  oc.accessor('side', {
    header: 'Side',
    cell: (i) => (
      <Badge tone={i.getValue() === 'BUY' ? 'long' : 'short'}>{i.getValue() === 'BUY' ? 'buy' : 'sell'}</Badge>
    ),
  }),
  oc.accessor('status', {
    header: 'Status',
    cell: (i) => (
      <Badge tone={STATUS[i.getValue()]?.tone ?? 'neutral'}>{STATUS[i.getValue()]?.label ?? i.getValue()}</Badge>
    ),
  }),
  oc.accessor('target_weight', {
    header: 'Target weight',
    cell: (i) => pct(i.getValue(), 2),
    meta: { align: 'right' },
  }),
  oc.accessor('requested_notional', { header: 'Requested', cell: (i) => usdt(i.getValue()), meta: { align: 'right' } }),
  oc.accessor('filled_notional', { header: 'Filled', cell: (i) => usdt(i.getValue()), meta: { align: 'right' } }),
  oc.accessor('fill_price', { header: 'Price', cell: (i) => price(i.getValue()), meta: { align: 'right' } }),
  oc.accessor('cost', { header: 'Cost', cell: (i) => usdt(i.getValue()), meta: { align: 'right' } }),
]
const tradeColumns = [
  tc.accessor('executed_at', { header: 'Time', cell: (i) => utc(i.getValue()) }),
  tc.accessor('symbol', { header: 'Asset' }),
  tc.accessor('side', {
    header: 'Side',
    cell: (i) => (
      <Badge tone={i.getValue() === 'BUY' ? 'long' : 'short'}>{i.getValue() === 'BUY' ? 'buy' : 'sell'}</Badge>
    ),
  }),
  tc.accessor('notional', { header: 'Value', cell: (i) => usdt(i.getValue()), meta: { align: 'right' } }),
  tc.accessor('quantity', { header: 'Quantity', cell: (i) => price(i.getValue()), meta: { align: 'right' } }),
  tc.accessor('price', { header: 'Price', cell: (i) => price(i.getValue()), meta: { align: 'right' } }),
  tc.accessor('cost', { header: 'Cost', cell: (i) => usdt(i.getValue()), meta: { align: 'right' } }),
]

export function Trades() {
  const [status, setStatus] = useState<OrderStatus>()
  const orders = useApi('/api/v1/orders', { status, limit: 1000 })
  const trades = useApi('/api/v1/trades', { limit: 1000 })
  return (
    <>
      <Card>
        <CardContent className="pt-3">
          <Tabs defaultValue="orders">
            <TabsList>
              <TabsTrigger value="orders">Orders</TabsTrigger>
              <TabsTrigger value="trades">Fills</TabsTrigger>
            </TabsList>
            <TabsContent value="orders" className="pt-3">
              <QueryState query={orders} what="orders">
                {({ data }) => (
                  <>
                    <CardHeader className="px-0 pt-0">
                      <CardTitle>Orders ({data.total})</CardTitle>
                      <label className="flex items-center gap-2 text-xs text-muted-foreground">
                        Status
                        <select
                          value={status ?? ''}
                          onChange={(e) => setStatus(isStatus(e.target.value) ? e.target.value : undefined)}
                          aria-label="Status filter"
                          className="h-7 rounded-sm border border-border bg-background px-1 text-sm text-foreground"
                        >
                          <option value="">all</option>
                          {Object.entries(STATUS).map(([k, v]) => (
                            <option key={k} value={k}>
                              {v.label}
                            </option>
                          ))}
                        </select>
                      </label>
                    </CardHeader>
                    <DataTable
                      label="Orders"
                      data={data.items}
                      columns={orderColumns}
                      filterPlaceholder="Filter…"
                      empty="No orders yet."
                    />
                  </>
                )}
              </QueryState>
            </TabsContent>
            <TabsContent value="trades" className="pt-3">
              <QueryState query={trades} what="fills">
                {({ data }) => (
                  <>
                    <CardTitle className="mb-2">Fills ({data.total})</CardTitle>
                    <DataTable
                      label="Fills"
                      data={data.items}
                      columns={tradeColumns}
                      filterPlaceholder="Filter…"
                      empty="No fills yet."
                    />
                  </>
                )}
              </QueryState>
            </TabsContent>
          </Tabs>
        </CardContent>
      </Card>
    </>
  )
}
