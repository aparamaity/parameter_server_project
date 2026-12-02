package paramserver

// TaskID identifies a push uniquely per worker (brief section 5.2). The server
// uses it to recognise a retried push and apply it at most once.
type TaskID struct {
	Worker uint32
	Seq    uint64 // 1, 2, 3, ... per client; 0 means "no id" (never deduplicated)
}

// Mode selects a consistency model (brief section 2.6, Part C4).
type Mode uint8

const (
	Eventual   Mode = iota // never wait (tau = infinity); the zero value
	Sequential             // tau = 0
	Bounded                // tau = Consistency.Tau
)

// Consistency is carried by every call; it is enforced from Part C4 onwards.
type Consistency struct {
	Mode Mode
	Tau  uint32 // only meaningful for Bounded
}

// Waiter is anything a task can depend on. *Task[T] implements it.
type Waiter interface {
	wait() error // blocks until done; returns the task's error
}

// CallOptions configure one push or pull. All fields are optional.
type CallOptions struct {
	Deps        []Waiter // tasks that must complete before this one is sent
	Iteration   uint64   // logical iteration number t (used by consistency checks)
	Consistency Consistency
}
