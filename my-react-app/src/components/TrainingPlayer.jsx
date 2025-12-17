import React, { useState, useEffect, useCallback } from 'react';
import ReactFlow, { 
  useNodesState, 
  useEdgesState, 
  Controls, 
  Background, 
  ReactFlowProvider,
  useReactFlow,
  MiniMap,
} from 'reactflow';
import dagre from 'dagre';
import 'reactflow/dist/style.css';
import {
  Box,
  Paper,
  Typography,
  IconButton,
  Slider,
  Chip,
  LinearProgress,
  Card,
  CardContent,
  Tooltip,
  Button,
  Stack,
  Avatar,
  alpha,
  Fade,
} from '@mui/material';
import {
  PlayArrow as PlayIcon,
  Pause as PauseIcon,
  SkipNext as NextIcon,
  SkipPrevious as PrevIcon,
  RestartAlt as RestartIcon,
  Speed as SpeedIcon,
  ZoomIn as ZoomInIcon,
  ZoomOut as ZoomOutIcon,
  FitScreen as FitScreenIcon,
  Info as InfoIcon,
  CheckCircle as CheckCircleIcon,
  Error as ErrorIcon,
  Settings as SettingsIcon,
  BarChart as BarChartIcon,
  ShowChart as ShowChartIcon,
  FilterAlt as FilterIcon,
  Download as DownloadIcon,
  Fullscreen as FullscreenIcon,
  Close as CloseIcon,
  DataObject as DataObjectIcon,
} from '@mui/icons-material';

// Importez votre composant RLTNode existant
import RLTNode from './RLTNode';

// Définir les types de nœuds
const nodeTypes = { 
  rltNode: RLTNode 
};

// Styles CSS pour les animations
const transitionStyles = `
  .react-flow__node {
    transition: transform 0.5s cubic-bezier(0.4, 0, 0.2, 1) !important;
  }
  
  @keyframes popIn {
    0% { transform: scale(0); opacity: 0; }
    80% { transform: scale(1.1); opacity: 1; }
    100% { transform: scale(1); opacity: 1; }
  }

  .rlt-node-card {
    animation: popIn 0.4s ease-out forwards;
    transition: all 0.3s ease;
  }
`;

const styles = {
  container: {
    position: 'relative',
    width: '100%',
    height: '100%',
    border: '1px solid',
    borderColor: 'divider',
    borderRadius: 2,
    overflow: 'hidden',
  },
  controls: {
    position: 'absolute',
    bottom: 20,
    left: '50%',
    transform: 'translateX(-50%)',
    display: 'flex',
    alignItems: 'center',
    gap: 2,
    backgroundColor: 'rgba(255, 255, 255, 0.95)',
    backdropFilter: 'blur(10px)',
    padding: '12px 24px',
    borderRadius: 3,
    boxShadow: '0 8px 32px rgba(0, 0, 0, 0.1)',
    zIndex: 10,
    border: '1px solid rgba(255, 255, 255, 0.2)',
  },
  infoPanel: {
    position: 'absolute',
    top: 20,
    right: 20,
    width: 350,
    maxHeight: '80%',
    backgroundColor: 'rgba(255, 255, 255, 0.95)',
    backdropFilter: 'blur(10px)',
    borderRadius: 3,
    boxShadow: '0 8px 32px rgba(0, 0, 0, 0.1)',
    zIndex: 10,
    border: '1px solid rgba(255, 255, 255, 0.2)',
    overflow: 'hidden',
  },
  speedControl: {
    position: 'absolute',
    top: 20,
    left: 20,
    backgroundColor: 'rgba(255, 255, 255, 0.95)',
    backdropFilter: 'blur(10px)',
    borderRadius: 3,
    padding: 1,
    zIndex: 10,
    border: '1px solid rgba(255, 255, 255, 0.2)',
  },
  zoomControl: {
    position: 'absolute',
    bottom: 100,
    right: 20,
    backgroundColor: 'rgba(255, 255, 255, 0.95)',
    backdropFilter: 'blur(10px)',
    borderRadius: 3,
    padding: 1,
    zIndex: 10,
    border: '1px solid rgba(255, 255, 255, 0.2)',
    display: 'flex',
    flexDirection: 'column',
    gap: 1,
  },
};

// Fonction pour obtenir la couleur selon le type d'événement
const getEventColor = (type) => {
  switch(type) {
    case 'NODE_INIT': return '#6b7280';
    case 'PILOT_RUN': return '#8b5cf6';
    case 'MUTE_VARS': return '#ef4444';
    case 'SPLIT_DECISION': return '#3b82f6';
    case 'MAKE_LEAF': return '#10b981';
    case 'TREE_START': return '#059669';
    case 'TREE_COMPLETE': return '#10b981';
    case 'TRAINING_COMPLETE': return '#10b981';
    default: return '#6b7280';
  }
};

// Fonction pour obtenir l'icône selon le type d'événement
const getEventIcon = (type) => {
  switch(type) {
    case 'NODE_INIT': return '🌱';
    case 'PILOT_RUN': return '🚀';
    case 'MUTE_VARS': return '🔇';
    case 'SPLIT_DECISION': return '⚖️';
    case 'MAKE_LEAF': return '🍃';
    case 'TREE_START': return '🌳';
    case 'TREE_COMPLETE': return '✅';
    case 'TRAINING_COMPLETE': return '🏁';
    default: return '❓';
  }
};

// Fonction pour obtenir la description de l'événement
const getEventDescription = (event) => {
  const { type, data } = event;
  
  switch(type) {
    case 'NODE_INIT':
      return `Initialized with ${data?.samples || 0} samples. Checking purity...`;
    case 'PILOT_RUN':
      return "⚡ Running pilot model to calculate variable importance scores...";
    case 'MUTE_VARS':
      return `🚫 Muting ${data?.muted_vars?.length || data?.mutedVars?.length || 0} noisy variables based on pilot scores.`;
    case 'SPLIT_DECISION':
      const splitDesc = data?.split_description || data?.splitDescription || '';
      return `Best split found: ${splitDesc}`;
    case 'MAKE_LEAF':
      const prediction = data?.prediction || data?.label?.split(': ')[1] || '';
      return `🛑 Stopping criteria met. Final Prediction: ${prediction}`;
    case 'TREE_START':
      return `🌳 Starting tree ${data?.tree_index || 0} construction`;
    case 'TREE_COMPLETE':
      return `✅ Tree ${data?.tree_index || 0} completed with ${data?.nodes || 0} nodes`;
    default:
      return `${type.replace(/_/g, ' ')} event`;
  }
};

// Fonction de layout automatique
const getLayout = (nodes, edges) => {
  const dagreGraph = new dagre.graphlib.Graph();
  dagreGraph.setDefaultEdgeLabel(() => ({}));
  dagreGraph.setGraph({ 
    rankdir: 'TB',
    nodesep: 150,
    ranksep: 120,
  });

  nodes.forEach((node) => {
    dagreGraph.setNode(node.id, { width: 280, height: 350 });
  });

  edges.forEach((edge) => {
    dagreGraph.setEdge(edge.source, edge.target);
  });

  dagre.layout(dagreGraph);

  return nodes.map((node) => {
    const pos = dagreGraph.node(node.id);
    return {
      ...node,
      position: { 
        x: pos ? pos.x - 140 : 0, 
        y: pos ? pos.y - 175 : 0 
      },
      type: 'rltNode',
    };
  });
};

// Fonction pour formater les données d'événement
const formatEventData = (event) => {
  if (!event || !event.type) {
    return {
      title: 'No Event',
      description: 'No event data available',
      icon: '❓',
      color: '#6b7280',
    };
  }

  const eventTypes = {
    NODE_INIT: {
      title: 'Node Initialization',
      description: 'Creating new tree node',
      icon: '🌱',
      color: '#6b7280',
    },
    PILOT_RUN: {
      title: 'Pilot Model Run',
      description: 'Running pilot model for feature selection',
      icon: '🚀',
      color: '#8b5cf6',
    },
    MUTE_VARS: {
      title: 'Variable Muting',
      description: 'Muting less important variables',
      icon: '🔇',
      color: '#ef4444',
    },
    SPLIT_DECISION: {
      title: 'Split Decision',
      description: 'Making split decision based on feature',
      icon: '⚖️',
      color: '#3b82f6',
    },
    MAKE_LEAF: {
      title: 'Leaf Creation',
      description: 'Creating leaf node with prediction',
      icon: '🍃',
      color: '#10b981',
    },
    TREE_START: {
      title: 'Tree Start',
      description: 'Starting new tree construction',
      icon: '🌳',
      color: '#059669',
    },
    TREE_COMPLETE: {
      title: 'Tree Complete',
      description: 'Tree construction finished',
      icon: '✅',
      color: '#10b981',
    },
    TRAINING_COMPLETE: {
      title: 'Training Complete',
      description: 'Model training finished',
      icon: '🏁',
      color: '#10b981',
    },
  };

  const eventType = eventTypes[event.type] || {
    title: event.type.replace(/_/g, ' '),
    description: 'Unknown event type',
    icon: '❓',
    color: '#6b7280',
  };

  return {
    ...eventType,
    details: event.data || {},
    timestamp: event.timestamp || new Date().toISOString(),
    nodeId: event.nodeId || event.node_id,
    parentId: event.parentId || event.parent_id,
    description: getEventDescription(event),
  };
};

// Fonction pour normaliser l'historique (compatible avec différents formats JSON)
const normalizeHistory = (history) => {
  if (!history || !Array.isArray(history)) return [];
  
  return history.map(event => {
    // Format standard attendu par RLTNode
    const normalized = {
      type: event.type || event.eventType,
      nodeId: event.nodeId || event.node_id || `node_${Math.random().toString(36).substr(2, 9)}`,
      parentId: event.parentId || event.parent_id,
      samples: event.samples || event.data?.samples,
      pilotData: event.pilotData || event.data?.pilot_data || [],
      mutedVars: event.mutedVars || event.data?.muted_vars || [],
      label: event.label || event.data?.label || '',
      splitFeature: event.splitFeature || event.data?.split_feature,
      data: event.data || {},
    };
    
    return normalized;
  });
};

// Composant principal
const TrainingPlayerInner = ({ history, datasetName, treeData }) => {
  const [nodes, setNodes, onNodesChange] = useNodesState([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState([]);
  const [currentStep, setCurrentStep] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [zoomLevel, setZoomLevel] = useState(1);
  const [selectedNode, setSelectedNode] = useState(null);
  const [normalizedHistory, setNormalizedHistory] = useState([]);
  
  const { fitView, zoomIn, zoomOut } = useReactFlow();

  // Normaliser l'historique au chargement
  useEffect(() => {
    if (history) {
      const normalized = normalizeHistory(history);
      setNormalizedHistory(normalized);
    }
  }, [history]);

  // Fonction pour rendre une étape
  const renderStep = useCallback((stepIndex) => {
    if (!normalizedHistory || normalizedHistory.length === 0) return;

    let tempNodes = [];
    let tempEdges = [];

    for (let i = 0; i <= stepIndex; i++) {
      const event = normalizedHistory[i];
      
      if (!event) continue;

      if (event.type === 'NODE_INIT') {
        tempNodes.push({
          id: event.nodeId,
          type: 'rltNode',
          data: { 
            label: 'Analyzing...', 
            samples: event.samples,
            isLeaf: false,
            pilotData: [],
            mutedVars: []
          },
          position: { x: 0, y: 0 }
        });

        if (event.parentId) {
          tempEdges.push({
            id: `e${event.parentId}-${event.nodeId}`,
            source: event.parentId,
            target: event.nodeId,
            type: 'smoothstep',
            animated: true,
            style: { strokeWidth: 2 }
          });
        }
      }
      else if (event.type === 'PILOT_RUN') {
      const nodeIndex = tempNodes.findIndex(n => n.id === event.nodeId);
      if (nodeIndex !== -1) {
        // Assurez-vous que pilotData est dans le bon format
        const pilotData = event.pilotData || event.data?.pilot_data || [];
        tempNodes[nodeIndex].data.pilotData = pilotData;
        tempNodes[nodeIndex].style = { 
          border: '2px solid #8b5cf6', 
          boxShadow: '0 0 20px rgba(139, 92, 246, 0.3)',
        };
      }
    }

      else if (event.type === 'MUTE_VARS') {
        const nodeIndex = tempNodes.findIndex(n => n.id === event.nodeId);
        if (nodeIndex !== -1) {
          tempNodes[nodeIndex].data.mutedVars = event.mutedVars;
        }
      }
      else if (event.type === 'SPLIT_DECISION') {
        const nodeIndex = tempNodes.findIndex(n => n.id === event.nodeId);
        if (nodeIndex !== -1) {
          tempNodes[nodeIndex].data.label = event.label;
          tempNodes[nodeIndex].data.splitFeature = event.splitFeature;
          tempNodes[nodeIndex].style = undefined;
        }
      }
      else if (event.type === 'MAKE_LEAF') {
        const nodeIndex = tempNodes.findIndex(n => n.id === event.nodeId);
        if (nodeIndex !== -1) {
          tempNodes[nodeIndex].data.label = event.label;
          tempNodes[nodeIndex].data.isLeaf = true;
          tempNodes[nodeIndex].style = undefined;
        }
      }
      // Gérer d'autres types d'événements
      else if (['TREE_START', 'TREE_COMPLETE', 'TRAINING_COMPLETE'].includes(event.type)) {
        // Ces événements ne créent pas de nœuds, mais nous les affichons dans le panneau d'informations
      }
    }

    // Appliquer le layout
    if (tempNodes.length > 0) {
      const layoutedNodes = getLayout(tempNodes, tempEdges);
      setNodes(layoutedNodes);
      setEdges(tempEdges);

      // Ajuster la vue
      setTimeout(() => {
        fitView({ duration: 800, padding: 0.2 });
      }, 100);
    }
  }, [normalizedHistory, setNodes, setEdges, fitView]);

  // Gestion de la lecture automatique
  useEffect(() => {
    let interval;
    if (isPlaying && currentStep < normalizedHistory.length - 1) {
      interval = setInterval(() => {
        setCurrentStep(prev => {
          if (prev >= normalizedHistory.length - 1) {
            setIsPlaying(false);
            return prev;
          }
          return prev + 1;
        });
      }, 1000 / speed);
    } else if (currentStep >= normalizedHistory.length - 1) {
      setIsPlaying(false);
    }
    return () => clearInterval(interval);
  }, [isPlaying, currentStep, normalizedHistory.length, speed]);

  // Rendre l'étape courante
  useEffect(() => {
    if (normalizedHistory && normalizedHistory.length > 0) {
      renderStep(currentStep);
    }
  }, [currentStep, renderStep, normalizedHistory]);

  const handleSpeedChange = (newSpeed) => {
    setSpeed(newSpeed);
  };

  const handleZoomIn = () => {
    zoomIn();
    setZoomLevel(prev => Math.min(prev + 0.25, 3));
  };

  const handleZoomOut = () => {
    zoomOut();
    setZoomLevel(prev => Math.max(prev - 0.25, 0.25));
  };

  const handleFitView = () => {
    fitView({ duration: 500, padding: 0.2 });
    setZoomLevel(1);
  };

  const currentEvent = normalizedHistory?.[currentStep] || {};
  const eventInfo = formatEventData(currentEvent);

  const handleNodeClick = (event, node) => {
    setSelectedNode(node);
  };

  if (!normalizedHistory || normalizedHistory.length === 0) {
    return (
      <Paper sx={{ ...styles.container, display: 'flex', flexDirection: 'column', justifyContent: 'center', alignItems: 'center' }}>
        <Box sx={{ textAlign: 'center', p: 4 }}>
          <DataObjectIcon sx={{ fontSize: 60, color: 'rgba(255, 255, 255, 0.8)', mb: 2 }} />
          <Typography variant="h5" gutterBottom color="white">
            No Training History Available
          </Typography>
          <Typography variant="body2" color="rgba(255, 255, 255, 0.8)" paragraph>
            The model was trained without history capture or the history data is empty.
          </Typography>
          <Button 
            variant="contained" 
            startIcon={<SettingsIcon />}
            sx={{ mt: 2 }}
            onClick={() => window.open('/train', '_blank')}
          >
            Train Model with History
          </Button>
        </Box>
      </Paper>
    );
  }

  return (
    <Box sx={styles.container}>
      {/* Injecter les styles CSS */}
      <style>{transitionStyles}</style>

      {/* Titre et informations */}
      <Paper sx={{ 
        position: 'absolute', 
        top: 10, 
        left: 10, 
        zIndex: 10,
        p: 1.5,
        backgroundColor: 'rgba(255, 255, 255, 0.95)',
        backdropFilter: 'blur(10px)',
        borderRadius: 2,
      }}>
        <Stack spacing={0.5}>
          <Typography variant="subtitle2" fontWeight={600} color="primary">
            RLT Training Visualization
          </Typography>
          <Typography variant="caption" color="text.secondary">
            Dataset: {datasetName || 'Unknown'}
          </Typography>
          <Typography variant="caption" color="text.secondary">
            Steps: {currentStep + 1}/{normalizedHistory.length}
          </Typography>
        </Stack>
      </Paper>

      {/* Speed Control */}
      <Paper sx={styles.speedControl}>
        <Stack spacing={1} alignItems="center">
          <Tooltip title="Playback Speed">
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
              <SpeedIcon fontSize="small" color="action" />
              <Typography variant="caption" color="text.secondary">
                {speed}x
              </Typography>
            </Box>
          </Tooltip>
          <Slider
            size="small"
            value={speed}
            onChange={(e, val) => handleSpeedChange(val)}
            min={0.25}
            max={3}
            step={0.25}
            sx={{ width: 80 }}
          />
        </Stack>
      </Paper>

      {/* Zoom Control */}
      <Paper sx={styles.zoomControl}>
        <Tooltip title="Zoom In">
          <IconButton size="small" onClick={handleZoomIn}>
            <ZoomInIcon />
          </IconButton>
        </Tooltip>
        <Tooltip title="Zoom Out">
          <IconButton size="small" onClick={handleZoomOut}>
            <ZoomOutIcon />
          </IconButton>
        </Tooltip>
        <Tooltip title="Fit View">
          <IconButton size="small" onClick={handleFitView}>
            <FitScreenIcon />
          </IconButton>
        </Tooltip>
        <Typography variant="caption" color="text.secondary" align="center" sx={{ mt: 0.5 }}>
          {zoomLevel.toFixed(2)}x
        </Typography>
      </Paper>

      {/* Info Panel */}
      <Paper sx={styles.infoPanel}>
        <Box sx={{ 
          backgroundColor: alpha(getEventColor(currentEvent.type), 0.1), 
          p: 2, 
          borderBottom: `1px solid ${alpha(getEventColor(currentEvent.type), 0.2)}` 
        }}>
          <Stack direction="row" spacing={2} alignItems="center">
            <Avatar sx={{ 
              backgroundColor: getEventColor(currentEvent.type), 
              color: 'white',
              fontSize: '1.2rem'
            }}>
              {getEventIcon(currentEvent.type)}
            </Avatar>
            <Box>
              <Typography variant="subtitle1" fontWeight={600}>
                {eventInfo.title}
              </Typography>
              <Typography variant="caption" color="text.secondary">
                {eventInfo.description}
              </Typography>
            </Box>
          </Stack>
        </Box>

        <Box sx={{ p: 2, maxHeight: 400, overflow: 'auto' }}>
          {/* Progress Bar */}
          <Box sx={{ mb: 3 }}>
            <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 0.5 }}>
              <Typography variant="caption" color="text.secondary">
                Training Progress
              </Typography>
              <Typography variant="caption" color="text.secondary">
                {Math.round((currentStep / normalizedHistory.length) * 100)}%
              </Typography>
            </Box>
            <LinearProgress 
              variant="determinate" 
              value={(currentStep / normalizedHistory.length) * 100}
              sx={{ height: 6, borderRadius: 3 }}
            />
          </Box>

          {/* Event Details */}
          <Stack spacing={2}>
            <Box>
              <Typography variant="caption" fontWeight={600} color="text.secondary" display="block" gutterBottom>
                Event Details
              </Typography>
              <Card variant="outlined" sx={{ p: 1.5 }}>
                <Stack spacing={1}>
                  <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                    <Typography variant="caption" color="text.secondary">Node ID:</Typography>
                    <Typography variant="caption" fontWeight={500}>
                      {currentEvent.nodeId || 'N/A'}
                    </Typography>
                  </Box>
                  <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                    <Typography variant="caption" color="text.secondary">Step:</Typography>
                    <Typography variant="caption" fontWeight={500}>
                      {currentStep + 1} of {normalizedHistory.length}
                    </Typography>
                  </Box>
                  <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                    <Typography variant="caption" color="text.secondary">Type:</Typography>
                    <Chip 
                      label={currentEvent.type || 'UNKNOWN'} 
                      size="small" 
                      sx={{ 
                        backgroundColor: alpha(getEventColor(currentEvent.type), 0.1),
                        color: getEventColor(currentEvent.type),
                        fontSize: '0.6rem',
                      }}
                    />
                  </Box>
                </Stack>
              </Card>
            </Box>

            {/* Event Data */}
            {currentEvent.data && Object.keys(currentEvent.data).length > 0 && (
              <Box>
                <Typography variant="caption" fontWeight={600} color="text.secondary" display="block" gutterBottom>
                  Data
                </Typography>
                <Card variant="outlined" sx={{ p: 1.5 }}>
                  <Stack spacing={1}>
                    {Object.entries(currentEvent.data).map(([key, value]) => (
                      <Box key={key} sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
                        <Typography variant="caption" color="text.secondary" sx={{ flexShrink: 0, mr: 1 }}>
                          {key.replace(/_/g, ' ')}:
                        </Typography>
                        <Typography 
                          variant="caption" 
                          fontWeight={500}
                          sx={{ 
                            wordBreak: 'break-word',
                            textAlign: 'right'
                          }}
                        >
                          {typeof value === 'object' 
                            ? JSON.stringify(value).length > 50 
                              ? JSON.stringify(value).substring(0, 50) + '...' 
                              : JSON.stringify(value)
                            : String(value).length > 50
                              ? String(value).substring(0, 50) + '...'
                              : String(value)
                          }
                        </Typography>
                      </Box>
                    ))}
                  </Stack>
                </Card>
              </Box>
            )}

            {/* Selected Node Info */}
            {selectedNode && (
              <Box>
                <Typography variant="caption" fontWeight={600} color="text.secondary" display="block" gutterBottom>
                  Selected Node
                </Typography>
                <Card variant="outlined" sx={{ p: 1.5 }}>
                  <Stack spacing={1}>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                      <Typography variant="caption" color="text.secondary">Status:</Typography>
                      <Typography variant="caption" fontWeight={500}>
                        {selectedNode.data.isLeaf ? 'Leaf' : 'Split'}
                      </Typography>
                    </Box>
                    {selectedNode.data.samples && (
                      <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
                        <Typography variant="caption" color="text.secondary">Samples:</Typography>
                        <Typography variant="caption" fontWeight={500}>
                          {selectedNode.data.samples}
                        </Typography>
                      </Box>
                    )}
                  </Stack>
                </Card>
              </Box>
            )}
          </Stack>
        </Box>
      </Paper>

      {/* Controls */}
      <Paper sx={styles.controls}>
        <Tooltip title="Restart">
          <IconButton 
            onClick={() => setCurrentStep(0)}
            disabled={currentStep === 0}
            size="small"
            sx={{ 
              backgroundColor: alpha('#6b7280', 0.1),
              '&:hover': { backgroundColor: alpha('#6b7280', 0.2) }
            }}
          >
            <RestartIcon />
          </IconButton>
        </Tooltip>

        <Tooltip title="Previous Step">
          <IconButton 
            onClick={() => setCurrentStep(prev => Math.max(0, prev - 1))}
            disabled={currentStep === 0}
            size="small"
            sx={{ 
              backgroundColor: alpha('#3b82f6', 0.1),
              '&:hover': { backgroundColor: alpha('#3b82f6', 0.2) }
            }}
          >
            <PrevIcon />
          </IconButton>
        </Tooltip>

        <Tooltip title={isPlaying ? "Pause" : "Play"}>
          <IconButton 
            onClick={() => setIsPlaying(!isPlaying)}
            color={isPlaying ? "primary" : "default"}
            size="small"
            sx={{ 
              backgroundColor: isPlaying ? alpha('#10b981', 0.2) : alpha('#6b7280', 0.1),
              '&:hover': { backgroundColor: isPlaying ? alpha('#10b981', 0.3) : alpha('#6b7280', 0.2) }
            }}
          >
            {isPlaying ? <PauseIcon /> : <PlayIcon />}
          </IconButton>
        </Tooltip>

        <Tooltip title="Next Step">
          <IconButton 
            onClick={() => setCurrentStep(prev => Math.min(normalizedHistory.length - 1, prev + 1))}
            disabled={currentStep === normalizedHistory.length - 1}
            size="small"
            sx={{ 
              backgroundColor: alpha('#3b82f6', 0.1),
              '&:hover': { backgroundColor: alpha('#3b82f6', 0.2) }
            }}
          >
            <NextIcon />
          </IconButton>
        </Tooltip>

        <Slider
          value={currentStep}
          onChange={(e, val) => {
            setIsPlaying(false);
            setCurrentStep(val);
          }}
          min={0}
          max={normalizedHistory.length - 1}
          sx={{ width: 300, mx: 3 }}
          valueLabelDisplay="auto"
          valueLabelFormat={(value) => `Step ${value + 1}`}
          marks={[
            { value: 0, label: 'Start' },
            { value: normalizedHistory.length - 1, label: 'End' },
          ]}
        />
      </Paper>

      {/* React Flow Graph */}
      <ReactFlow
        nodes={nodes}
        edges={edges}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onNodeClick={handleNodeClick}
        nodesDraggable={true}
        nodesConnectable={false}
        elementsSelectable={true}
        nodeTypes={nodeTypes}
        fitView
        minZoom={0.1}
        maxZoom={3}
        defaultEdgeOptions={{
          type: 'smoothstep',
          animated: true,
          style: { strokeWidth: 2, stroke: '#94a3b8' },
        }}
        attributionPosition="bottom-right"
      >
        <Background 
          color="#94a3b8" 
          gap={32} 
          variant="dots"
          size={1}
        />
        <Controls 
          showInteractive={true}
          style={{
            backgroundColor: 'rgba(255, 255, 255, 0.9)',
            borderRadius: 8,
            padding: 4,
          }}
        />
        <MiniMap 
          nodeStrokeColor={(n) => {
            const isLeaf = n.data?.isLeaf;
            return isLeaf ? '#10b981' : '#3b82f6';
          }}
          nodeColor={(n) => {
            const isLeaf = n.data?.isLeaf;
            return isLeaf ? '#d1fae5' : '#dbeafe';
          }}
          maskColor="rgba(255, 255, 255, 0.6)"
          style={{
            backgroundColor: 'rgba(255, 255, 255, 0.9)',
            borderRadius: 8,
          }}
        />
        
        {/* Panel pour les statistiques */}
        <div style={{
          position: 'absolute',
          top: '10px',
          left: '10px',
          zIndex: 10,
          backgroundColor: 'rgba(255, 255, 255, 0.9)',
          padding: '10px',
          borderRadius: '8px',
          boxShadow: '0 2px 8px rgba(0,0,0,0.1)'
        }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
            <div style={{ fontSize: '12px', fontWeight: '600', color: '#6b7280' }}>
              Tree Statistics
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ fontSize: '11px', color: '#4b5563' }}>Nodes:</span>
              <span style={{ fontSize: '11px', fontWeight: '600' }}>{nodes.length}</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ fontSize: '11px', color: '#4b5563' }}>Edges:</span>
              <span style={{ fontSize: '11px', fontWeight: '600' }}>{edges.length}</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ fontSize: '11px', color: '#4b5563' }}>Leaves:</span>
              <span style={{ fontSize: '11px', fontWeight: '600' }}>
                {nodes.filter(n => n.data?.isLeaf).length}
              </span>
            </div>
          </div>
        </div>
      </ReactFlow>
    </Box>
  );
};

// Wrapper pour ReactFlowProvider
const TrainingPlayer = (props) => {
  return (
    <ReactFlowProvider>
      <TrainingPlayerInner {...props} />
    </ReactFlowProvider>
  );
};

export default TrainingPlayer;