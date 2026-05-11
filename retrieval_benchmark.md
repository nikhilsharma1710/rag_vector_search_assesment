# Retrieval Benchmark: Strategy A vs Strategy B

- Corpus size: 10 chunks
- Embedding model: `textembedding-gecko@003` (mocked; locally backed by `all-MiniLM-L6-v2`, 384-dim)
- Generative model for expansion: `MockGenerativeModel` (stand-in for `vertexai.generative_models.GenerativeModel`)
- Similarity: cosine (dot product on L2-normalized vectors)
- Top-k: 3

Strategy A is direct embedding search on the raw user query.
Strategy B rewrites the query through a (mocked) `GenerativeModel` to
expand it with synonyms and related technical terms before encoding.

## Query: How does the system handle peak load?

**Expanded form (Strategy B):**  
> Techniques and infrastructure patterns for handling traffic spikes and sudden load, including horizontal autoscaling, load balancers, read-through caching with Redis, database read replicas, queue-based load leveling, rate limiting, and capacity planning for bursts.

**Strategy A - Raw vector search**
```
1. (score=0.576) Queue-based load leveling decouples producers from consumers. When request volume spikes, work is buffered in a message queue such as SQS or Kafka and consumed at a steady rate by the workers downstr…
2. (score=0.519) Modern web applications use horizontal autoscaling to deal with unpredictable traffic. The autoscaler watches metrics like CPU utilization and request latency, and when thresholds are breached for a…
3. (score=0.476) Load balancers distribute incoming requests across a fleet of backend servers. Common algorithms include round-robin, least-connections, and consistent hashing. Health checks remove unhealthy nodes f…
```
**Strategy B - Query expansion + vector search**
```
1. (score=0.674) Caching is one of the cheapest ways to absorb traffic spikes. A read-through cache like Redis or Memcached sits between the app server and the database, serving hot keys in microseconds and shielding…
2. (score=0.639) Queue-based load leveling decouples producers from consumers. When request volume spikes, work is buffered in a message queue such as SQS or Kafka and consumed at a steady rate by the workers downstr…
3. (score=0.591) Modern web applications use horizontal autoscaling to deal with unpredictable traffic. The autoscaler watches metrics like CPU utilization and request latency, and when thresholds are breached for a…
```
_Top-3 overlap: 2/3._

## Query: What prevents cascading failures between services?

**Expanded form (Strategy B):**  
> Preventing cascading failures and fault propagation between microservices using circuit breakers, bulkheads, timeouts, retry budgets, and back-pressure to isolate failure domains.

**Strategy A - Raw vector search**
```
1. (score=0.534) Microservices isolate failure domains. A spike in one service does not consume threads from another, provided inter-service calls use bulkheads, timeouts, and back-pressure. Without those guardrails…
2. (score=0.446) Circuit breakers protect a system from cascading failures. When a downstream call fails repeatedly, the breaker trips and short-circuits subsequent calls for a cooldown window, giving the downstream…
3. (score=0.437) Load balancers distribute incoming requests across a fleet of backend servers. Common algorithms include round-robin, least-connections, and consistent hashing. Health checks remove unhealthy nodes f…
```
**Strategy B - Query expansion + vector search**
```
1. (score=0.692) Microservices isolate failure domains. A spike in one service does not consume threads from another, provided inter-service calls use bulkheads, timeouts, and back-pressure. Without those guardrails…
2. (score=0.417) Load balancers distribute incoming requests across a fleet of backend servers. Common algorithms include round-robin, least-connections, and consistent hashing. Health checks remove unhealthy nodes f…
3. (score=0.412) Circuit breakers protect a system from cascading failures. When a downstream call fails repeatedly, the breaker trips and short-circuits subsequent calls for a cooldown window, giving the downstream…
```
_Top-3 overlap: 3/3._

## Query: How can we reduce response latency for users?

**Expanded form (Strategy B):**  
> Reducing user-facing response latency through CDN edge caching of static assets, in-memory caches for hot keys, connection pooling for database and TCP reuse, and putting content closer to users.

**Strategy A - Raw vector search**
```
1. (score=0.421) Caching is one of the cheapest ways to absorb traffic spikes. A read-through cache like Redis or Memcached sits between the app server and the database, serving hot keys in microseconds and shielding…
2. (score=0.371) A content delivery network pushes static assets to edge points of presence close to the user. This offloads bandwidth from origin servers and reduces latency for cacheable responses, particularly for…
3. (score=0.356) Queue-based load leveling decouples producers from consumers. When request volume spikes, work is buffered in a message queue such as SQS or Kafka and consumed at a steady rate by the workers downstr…
```
**Strategy B - Query expansion + vector search**
```
1. (score=0.646) A content delivery network pushes static assets to edge points of presence close to the user. This offloads bandwidth from origin servers and reduces latency for cacheable responses, particularly for…
2. (score=0.591) Caching is one of the cheapest ways to absorb traffic spikes. A read-through cache like Redis or Memcached sits between the app server and the database, serving hot keys in microseconds and shielding…
3. (score=0.451) Rate limiting and admission control reject excess traffic at the edge. Token-bucket and leaky-bucket algorithms enforce per-client quotas and protect shared infrastructure from noisy neighbors. Retur…
```
_Top-3 overlap: 2/3._
