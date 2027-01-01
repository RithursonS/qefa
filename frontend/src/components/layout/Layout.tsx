import { NavLink } from 'react-router-dom'
import { BarChart2, Cpu, Scale, Image } from 'lucide-react'

const NAV = [
  { to: '/',              icon: BarChart2, label: 'Dashboard',        end: true  },
  { to: '/compare',       icon: Scale,     label: 'Comparison',       end: true  },
  { to: '/predict',       icon: Cpu,       label: 'MNIST Predict',    end: true  },
  { to: '/predict/cifar', icon: Image,     label: 'CIFAR-10 Predict', end: true  },
]

export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex min-h-screen bg-base text-slate-100">
      {/* Sidebar */}
      <aside className="w-56 flex-shrink-0 border-r border-border flex flex-col py-6 px-4 gap-2">
        {/* Logo */}
        <div className="mb-6 px-2">
          <span className="text-lg font-bold text-qefa">QEFA</span>
          <span className="text-lg font-bold text-white"> Explorer</span>
          <p className="text-[10px] text-slate-500 mt-0.5 uppercase tracking-widest">
            Federated Learning
          </p>
        </div>

        {NAV.map(({ to, icon: Icon, label, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            className={({ isActive }) =>
              `flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors
               ${isActive
                 ? 'bg-qefa/10 text-qefa'
                 : 'text-slate-400 hover:text-slate-100 hover:bg-card'
               }`
            }
          >
            <Icon size={16} />
            {label}
          </NavLink>
        ))}
      </aside>

      {/* Main content */}
      <main className="flex-1 overflow-auto">
        {children}
      </main>
    </div>
  )
}
